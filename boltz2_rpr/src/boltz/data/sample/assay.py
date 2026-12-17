"""Assay-grouped sampling, following Algorithm 4 of the Boltz-2 paper.

The affinity head is supervised mainly through differences between compounds measured
in the same assay, weighted 2.0 against the absolute term, because an IC50 is not
comparable across assays: it depends on substrate concentration, and the Cheng-Prusoff
correction needs metadata public records rarely carry.  A difference taken inside one
assay cancels that.

Two conditions have to hold for any of it to fire, and both were violated before:
consecutive samples must share an assay, and the batch must hold more than one of
them.  With a plain random sampler and batch_size=1, affinity_pairwise_loss reads
exactly 0.0 -- which is what it did for every logged step of v1 through v4.

Assays are drawn with probability proportional to the interquartile range of their
affinity values (the paper's activity-cliff score), then `group_size` compounds are
drawn from the chosen assay and yielded consecutively so a batch of that size holds
one assay.  Records without an assay id fall back to uniform single draws; they can
still train the absolute term.
"""

from dataclasses import replace
from typing import Iterator, List

import numpy as np
from numpy.random import RandomState

from boltz.data.types import Record
from boltz.data.sample.sampler import Sample, Sampler


class AssayCliffSampler(Sampler):
    """Sample whole assays with probability proportional to their activity spread."""

    def __init__(self, group_size: int = 5, min_group: int = 2) -> None:
        """
        Parameters
        ----------
        group_size : int
            How many compounds to emit consecutively from one assay.  Should match the
            dataloader's batch size, or the batch will straddle two assays.
        min_group : int
            Assays with fewer members than this cannot form a difference pair and are
            pooled into the unassigned set.
        """
        self.group_size = group_size
        self.min_group = min_group
        self._prepared_for = None
        self._assays: list[list[int]] = []
        self._weights = None
        self._loose: list[int] = []

    def _prepare(self, records: List[Record]) -> None:
        by_assay: dict[str, list[int]] = {}
        loose: list[int] = []
        for i, r in enumerate(records):
            aid = getattr(getattr(r, "affinity", None), "assay_id", None)
            if aid:
                by_assay.setdefault(aid, []).append(i)
            else:
                loose.append(i)
        assays, iqrs = [], []
        for aid, idx in by_assay.items():
            if len(idx) < self.min_group:
                loose.extend(idx)
                continue
            vals = [records[i].affinity.value for i in idx
                    if getattr(records[i].affinity, "value", None) is not None]
            if len(vals) < self.min_group:
                loose.extend(idx)
                continue
            q1, q3 = np.percentile(vals, [25, 75])
            assays.append(idx)
            # A floor keeps flat assays reachable instead of unsampleable; without it
            # any assay whose values coincide would get probability exactly zero.
            iqrs.append(max(float(q3 - q1), 1e-3))
        self._assays = assays
        self._loose = loose
        self._weights = (np.asarray(iqrs) / sum(iqrs)) if assays else None
        self._prepared_for = len(records)

    def sample(self, records: List[Record], random: RandomState) -> Iterator[Sample]:
        """Yield samples indefinitely, group_size at a time from one assay."""
        if self._prepared_for != len(records):
            self._prepare(records)

        def emit(i: int) -> Sample:
            rec = records[i]
            chains = [c for c in rec.chains if c.valid]
            interfaces = [j for j in rec.interfaces if j.valid]
            return Sample(record=replace(rec, chains=chains, interfaces=interfaces))

        n_loose = len(self._loose)
        p_loose = n_loose / max(len(records), 1)
        while True:
            if self._assays and random.random_sample() >= p_loose:
                a = self._assays[random.choice(len(self._assays), p=self._weights)]
                # Always emit exactly group_size, drawing with replacement when the
                # assay is smaller.  Emitting fewer lets the next assay spill into the
                # same batch, and a batch holding two assays contributes no valid
                # difference pair for the compounds that straddle the boundary.
                idx = random.choice(a, size=self.group_size,
                                    replace=len(a) < self.group_size)
                for i in idx:
                    yield emit(int(i))
            elif n_loose:
                yield emit(self._loose[random.randint(0, n_loose)])
            else:
                yield emit(random.randint(0, len(records)))
