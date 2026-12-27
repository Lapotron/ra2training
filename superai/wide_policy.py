"""Function-preserving GRU expansion for V1 policy comparisons.

Run the same training loop with a fresh optimizer for each width. Save wide
state dictionaries with their hidden size. Use export_width for binaries
and build the matching actor with /DEXPERIMENTAL_GRU=512, 768 or 1536.
"""

import numpy as np
import torch
from torch import nn

from learner import MODEL_MAGIC, Policy, _atomic_file


HEADERS = {256: MODEL_MAGIC, 512: b"RA2GR512", 768: b"RA2GR768", 1536: b"RA2G1536"}


def export_width(model, path):
    """Atomically export an FP32 actor with an unambiguous width header."""
    if not isinstance(model, Policy) or model.gru.hidden_size not in HEADERS:
        raise ValueError("Expected a supported V1 policy width")
    width = model.gru.hidden_size
    if (model.gru.input_size != 160 or model.gru.num_layers != 1 or model.gru.bidirectional
            or model.out.in_features != width or model.out.out_features != 13):
        raise ValueError("Incompatible actor dimensions")
    with _atomic_file(path) as stream:
        stream.write(HEADERS[width])
        # Preserve the V1 ordering while emitting a distinct header for each
        # larger model. Learner.export remains restricted to the old actor.
        for parameter in Policy.actor_parameters(model):
            values = parameter.detach().float().cpu().numpy().astype("<f4", copy=False)
            if not np.isfinite(values).all():
                raise ValueError("Non-finite model parameter")
            stream.write(values.tobytes())


class _WidePolicy(Policy):
    # Policy.forward and packed infer the hidden width from the GRU.
    def actor_parameters(self):
        if self.gru.hidden_size != 256:
            raise ValueError("The V1 binary actor requires 256 recurrent units")
        return super().actor_parameters()


@torch.no_grad()
def widened(model, hidden, seed):
    """Return an independent trainable copy, including a 256-unit control.

    Standard zero initial states preserve the old policy up to floating-point
    roundoff. For a continued game, zero-pad its original hidden state on the
    right. New units read every input immediately, and their outgoing weights
    start at zero so the first update can learn how to use them.
    """
    if not isinstance(model, Policy) or model.gru.hidden_size != 256:
        raise ValueError("Expected a V1 learner.Policy with 256 recurrent units")
    if type(hidden) is not int or hidden not in HEADERS:
        raise ValueError("Expected a hidden size of 256, 512, 768 or 1536")

    # Initialize on CPU with a private RNG scope so paired experiments retain
    # their original minibatch order and CUDA random streams.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(seed)
        wide = _WidePolicy()
        if hidden != 256:
            wide.gru = nn.GRU(model.gru.input_size, hidden, batch_first=True)
            wide.out = nn.Linear(hidden, model.out.out_features)
    wide.to(model.gru.weight_ih_l0)
    wide.train(model.training)
    for name in ("scalar", "entity", "conv1", "conv2"):
        getattr(wide, name).load_state_dict(getattr(model, name).state_dict())

    # PyTorch stacks reset, update and candidate rows. Copy the original
    # prefix of each gate separately, blocking new-to-original connections.
    for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"):
        source = getattr(model.gru, name).view(3, 256, -1)
        rows = getattr(wide.gru, name).view(3, hidden, -1)[:, :256]
        rows.zero_()
        rows[:, :, :source.size(-1)].copy_(source)
    wide.out.weight[:, :256].copy_(model.out.weight)
    wide.out.weight[:, 256:].zero_()
    wide.out.bias.copy_(model.out.bias)
    return wide
