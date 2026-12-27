"""A conservative learning rate for the independent 8M Ice self-play branch."""
import duel
import ice_start
import learner
import remote_selfplay

RATE = 5e-5


class TacticalLearner(ice_start.StarterLearner):
    def warm_start(self, checkpoint):
        super().warm_start(checkpoint)
        if not self.optimizer.state or not self.updates:
            raise ValueError("Expected trained weights with Adam state")
        # Change the step size once. The inherited momentum and the RNG stream
        # remain intact, and v0000.pt records the new rate for all retries.
        for group in self.optimizer.param_groups:
            group["lr"] = RATE


class TacticalLeague(remote_selfplay.RemoteLeague):
    learner = TacticalLearner

    def settings(self):
        return dict(super().settings(), lr=RATE, gae_lambda=learner.GAE_LAMBDA,
                    tactics_sha=duel.digest(__file__))

    def fit(self, net, episodes):
        if any(group["lr"] != RATE for group in net.optimizer.param_groups):
            raise ValueError("Tactical optimizer rate changed")
        stats = super().fit(net, episodes)
        stats.update(lr=RATE, gae_lambda=learner.GAE_LAMBDA,
                     effective_lr=RATE*stats["retention"]["accepted_scale"])
        return stats
