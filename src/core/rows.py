"""Row ordering and source selection, separate from the statistical update."""
import copy

import numpy as np

from .samplers import StateIO


class SourceRows(StateIO):
    """Draw lazily; cycle through a fixed permutation of each source.

    Orders are shuffled once, matching the legacy cycle behavior. Row IDs must
    index the same dataset on restore. Use without worker prefetching.
    """
    def __init__(self, sampler, rows_by_source, *, seed=42):
        self.sampler = sampler
        if set(rows_by_source) != set(sampler.sources):
            raise ValueError("rows must cover exactly the sampler sources")
        self.rows = {s: list(rows_by_source[s]) for s in sampler.sources}
        flat = [row for rows in self.rows.values() for row in rows]
        if (any(not rows for rows in self.rows.values())
                or any(not isinstance(row, int) or row < 0 for row in flat)
                or len(set(flat)) != len(flat)):
            raise ValueError("provide nonempty sources with unique nonnegative integer row IDs")
        # Match pandas sample(frac=1) in sorted group order without touching
        # global NumPy state. Only source selection draws randomness after init.
        self.source_rng = np.random.default_rng(seed)
        row_rng = np.random.RandomState(seed)
        self.orders = {s: row_rng.permutation(self.rows[s]).tolist() for s in sorted(self.rows)}
        self.positions = dict.fromkeys(sampler.sources, 0)

    def draw(self):
        source = self.sampler.sources[int(self.source_rng.choice(
            len(self.sampler.sources), p=self.sampler.probabilities()))]
        position = self.positions[source]
        row = self.orders[source][position % len(self.orders[source])]
        self.positions[source] += 1
        return source, row

    def state_dict(self):
        return copy.deepcopy({
            "version": 2, "sources": list(self.sampler.sources), "rows": self.rows,
            "orders": self.orders, "positions": self.positions,
            "source_rng": self.source_rng.bit_generator.state,
        })

    def load_state_dict(self, state):
        if (state["version"] not in (1, 2) or tuple(state["sources"]) != self.sampler.sources
                or state["rows"] != self.rows):
            raise ValueError("row mapping or source order differs from saved state")
        for source in self.sampler.sources:
            if sorted(state["orders"][source]) != sorted(self.rows[source]):
                raise ValueError("invalid saved row permutation")
        if (set(state["positions"]) != set(self.sampler.sources)
                or any(not isinstance(n, int) or n < 0 for n in state["positions"].values())):
            raise ValueError("invalid saved row positions")
        # Version 1 also stored unused shuffle RNGs. Saved orders are sufficient.
        source_rng = np.random.default_rng()
        source_rng.bit_generator.state = copy.deepcopy(state["source_rng"])
        self.orders = copy.deepcopy(state["orders"])
        self.positions = copy.deepcopy(state["positions"])
        self.source_rng = source_rng
