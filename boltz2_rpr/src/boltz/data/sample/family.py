"""Temperature sampler over protein families.

The macrocycle corpus is long-tailed on the protein axis: 220 families, median 11
pairs, but the largest holds 4,390 -- so uniform sampling over PAIRS gives the two
biggest families 40% of the probability mass and an effective family count of 10.1
out of 220.  The evaluation set is capped at 20 pairs per family, so training on the
raw pair distribution optimises for a distribution the model is not judged on.

Sampling a family with probability proportional to n^alpha and then a pair uniformly
within it interpolates between the two: alpha=1 reproduces pair-uniform sampling,
alpha=0 gives every family equal weight.  alpha=0.5 raises the effective family count
from 10.1 to 77.4 while still leaving the largest family ~5% of the mass, so no data
is discarded -- only re-weighted.
"""

import json
from collections import defaultdict
from dataclasses import replace
from typing import Iterator, List, Optional

import numpy as np
from numpy.random import RandomState

from boltz.data.types import Record
from boltz.data.sample.sampler import Sample, Sampler


class FamilyTemperatureSampler(Sampler):
    """Sample family ~ n^alpha, then a record uniformly inside that family."""

    def __init__(self, family_map: str, alpha: float = 0.5) -> None:
        self.alpha = float(alpha)
        with open(family_map) as f:
            self.family_of = json.load(f)      # {record_id: family_id}
        self._cache: Optional[tuple] = None

    def _groups(self, records: List[Record]) -> tuple:
        # records are the split-filtered training subset, so bind the grouping to
        # this exact list rather than to the full manifest
        if self._cache is not None and self._cache[0] == len(records):
            return self._cache[1:]
        idx = defaultdict(list)
        for i, r in enumerate(records):
            idx[self.family_of.get(r.id, r.id)].append(i)
        fams = sorted(idx)
        members = [np.asarray(idx[f]) for f in fams]
        w = np.array([len(m) for m in members], dtype=float) ** self.alpha
        w /= w.sum()
        self._cache = (len(records), members, w)
        return members, w

    def sample(self, records: List[Record], random: RandomState) -> Iterator[Sample]:
        members, w = self._groups(records)
        while True:
            g = members[random.choice(len(members), p=w)]
            record = records[int(g[random.randint(0, len(g))])]
            chains = [c for c in record.chains if c.valid]
            interfaces = [i for i in record.interfaces if i.valid]
            yield Sample(record=replace(record, chains=chains, interfaces=interfaces))
