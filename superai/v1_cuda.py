"""Optional FP32 cuDNN execution for training V1 on complete matches.

Packed PPO dispatches every truncated gradient segment together. The original
learner owns verification, loss, masks, returns, device choice and checkpoints.
"""

import torch
from torch import nn
from torch.nn import functional as F

import learner


def recurrent(gru, encoded, lengths, unroll=learner.UNROLL):
    """Run a batch-first single-layer GRU with detached truncated gradients."""
    dense = nn.utils.rnn.pad_sequence(encoded.split(lengths), batch_first=True)
    width, time, channels = dense.shape
    segments = (time + unroll - 1) // unroll
    if segments == 1 or not torch.is_grad_enabled():
        output, _ = gru(dense)
    else:
        # A state at t depends only on the observed prefix through t. The
        # original loop detaches that state at every truncation boundary.
        # Recompute the inputs to those boundaries at current weights, then
        # evaluate all independent backward graphs in one larger cuDNN call.
        with torch.no_grad():
            prefix, _ = gru(dense[:, : (segments - 1) * unroll])
            boundaries = F.pad(prefix[:, unroll - 1 :: unroll], (0, 0, 1, 0))
            h0 = boundaries.reshape(1, width * segments, -1)
        padded = F.pad(dense, (0, 0, 0, segments * unroll - time))
        flat, _ = gru(padded.reshape(width * segments, unroll, channels), h0)
        output = flat.reshape(width, segments * unroll, -1)
    # Recurrence is causal. A shorter match's padding cannot affect any
    # output in this selection. No output or hidden state crosses matches.
    return torch.cat([output[i, :n] for i, n in enumerate(lengths)])


def packed(model, x, lengths):
    output = model.out(recurrent(model.gru, model.encode(x), lengths))
    return output[:, :12].reshape(-1, 4, 3), output[:, 12]


class Learner(learner.Learner):
    """Only change warm CUDA PPO updates. Keep stock verification and BC."""

    segmented = False
    parallel_batches = 0

    def _fit_batch(self, episodes, epochs, ppo, verify):
        # Adam's first update is sensitive to tiny summation differences.
        self.parallel_batches = 0
        self.segmented = bool(ppo and self.accelerated and self.optimizer.state)
        return super()._fit_batch(episodes, epochs, ppo, verify)

    def _packed_batch(self, games, ppo):
        if not self.segmented:
            return super()._packed_batch(games, ppo)
        self.optimizer.zero_grad(set_to_none=True)
        x, mask, actions, targets = [torch.cat(col) for col in zip(*games, strict=True)]
        logits, values = packed(self.model, x, [len(g[0]) for g in games])
        stats = self._loss(logits, values, mask, actions, targets, ppo)
        stats[0].mean().backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 0.5, error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        self.parallel_batches += 1
        return torch.stack([v.detach().sum() for v in stats])
