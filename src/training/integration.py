"""Minimal single-process optimizer-step integration, independent of TRL."""
from collections import Counter
import copy
import math

from ..core.samplers import StateIO


class OptimizerFeedback:
    """Aggregate source means using preference-pair counts, never sequence counts."""
    def __init__(self):
        self.sums = {}
        self.counts = {}

    def observe(self, source, mean_loss, pairs):
        if not isinstance(pairs, int) or pairs <= 0 or not math.isfinite(mean_loss):
            raise ValueError("expected finite mean loss and positive integer pair count")
        self.sums[source] = self.sums.get(source, 0.0) + float(mean_loss) * pairs
        self.counts[source] = self.counts.get(source, 0) + pairs

    def statistics(self):
        return {s: (self.sums[s] / count, count) for s, count in self.counts.items()}

    def commit(self, sampler):
        statistics = self.statistics()
        sampler.update(sampler.step + 1, statistics)
        self.sums.clear()
        self.counts.clear()
        return statistics


class TrainingSampler(StateIO):
    """Shared interface for DUCB and uniform policies, rows, and feedback.

    Save at optimizer boundaries alongside model/optimizer state. The caller must
    restore those and any framework RNGs separately. No asynchronous prefetch,
    distributed reduction, or skipped mixed-precision optimizer steps is supported.
    """
    def __init__(self, rows):
        self.rows = rows
        self.sampler = rows.sampler
        self.feedback = OptimizerFeedback()

    def draw(self, pairs):
        if not isinstance(pairs, int) or pairs <= 0:
            raise ValueError("pairs must be a positive integer")
        return [self.rows.draw() for _ in range(pairs)]

    def state_dict(self):
        if self.feedback.counts or self.rows.positions != self.sampler.counts:
            raise RuntimeError("checkpoint only at optimizer boundaries")
        return copy.deepcopy({"version": 1, "sampler": self.sampler.state_dict(),
                              "rows": self.rows.state_dict()})

    def load_state_dict(self, state):
        if state["version"] != 1 or self.feedback.counts:
            raise ValueError("incompatible state or pending optimizer feedback")
        if state["rows"]["positions"] != state["sampler"]["counts"]:
            raise ValueError("saved row positions and feedback counts differ")
        # Check the complete checkpoint before mutating either live component.
        candidate = copy.deepcopy(self.rows)
        candidate.sampler.load_state_dict(state["sampler"])
        candidate.load_state_dict(state["rows"])
        self.sampler.load_state_dict(state["sampler"])
        self.rows.load_state_dict(state["rows"])

    def optimizer_step(self, optimizer, loss_fn, microbatch_sizes):
        """Run one accumulated step using unscaled, source-mean scalar losses.

        loss_fn receives [(source, row_id), ...] for one microbatch and returns
        {source: (differentiable mean pair loss, pair_count)}. It owns dataset
        lookup/collation/model forward, including chosen/rejected layout. Return
        raw means before gradient-accumulation scaling. Every pair must contribute
        once. On failure, reload the last complete training checkpoint before retry.
        """
        sizes = list(microbatch_sizes)
        if not sizes or any(not isinstance(n, int) or n <= 0 for n in sizes):
            raise ValueError("microbatch sizes must be positive integers")
        if self.feedback.counts:
            raise RuntimeError("pending optimizer feedback")
        optimizer.zero_grad()
        total_pairs = sum(sizes)
        for size in sizes:
            rows = self.draw(size)
            losses = loss_fn(rows)
            expected = Counter(source for source, _ in rows)
            if {s: n for s, (_, n) in losses.items()} != dict(expected):
                raise ValueError("loss source counts do not match sampled preference pairs")
            loss_sum = None
            for source, (mean, pairs) in losses.items():
                self.feedback.observe(source, float(mean.detach().item()), pairs)
                term = mean * pairs / total_pairs
                loss_sum = term if loss_sum is None else loss_sum + term
            loss_sum.backward()
        optimizer.step()
        return self.feedback.commit(self.sampler)
