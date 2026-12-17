"""Family-balanced assay sampling, for ablation A1 (family-equal replay).

A1 asks whether RPR's gain comes from balancing families or from concentrating on the
worst ones, so its source stream must give every family equal sampling mass while
keeping everything else about M7.  Drawing single records uniformly per family would
also destroy the assay groups the pairwise loss needs (a batch of five would almost
never share an assay), so this sampler picks a family with probability ~ n_f^alpha
(alpha=0: uniform), then an assay inside that family with the same IQR weighting as
AssayCliffSampler, and emits group_size records of that assay restricted to the
family.  An assay spanning several families is thus split per family, so a batch
stays inside one family and one assay.  Records of a family with no usable assay
group fall back to single uniform draws within the family.
"""
import json
from dataclasses import replace
from typing import Iterator, List

import numpy as np
from numpy.random import RandomState

from boltz.data.types import Record
from boltz.data.sample.sampler import Sample, Sampler


class FamilyAssaySampler(Sampler):
    """family ~ n^alpha, then assay ~ IQR within the family, then group_size records."""

    def __init__(self, family_map: str, group_size: int = 5, min_group: int = 2,
                 alpha: float = 0.0) -> None:
        with open(family_map) as f:
            self.family_of = json.load(f)          # {record_id: family index}
        self.group_size = int(group_size)
        self.min_group = int(min_group)
        self.alpha = float(alpha)
        self._prepared_for = None

    def _prepare(self, records: List[Record]) -> None:
        fams: dict = {}
        for i, r in enumerate(records):
            f = self.family_of.get(r.id, r.id)
            aid = getattr(getattr(r, "affinity", None), "assay_id", None)
            d = fams.setdefault(f, {"assays": {}, "all": []})
            d["all"].append(i)
            if aid:
                d["assays"].setdefault(aid, []).append(i)
        self._fams = []
        for f in sorted(fams, key=str):
            d = fams[f]
            groups, iqrs = [], []
            for idx in d["assays"].values():
                vals = [records[i].affinity.value for i in idx
                        if getattr(records[i].affinity, "value", None) is not None]
                if len(idx) < self.min_group or len(vals) < self.min_group:
                    continue
                q1, q3 = np.percentile(vals, [25, 75])
                groups.append(np.asarray(idx))
                iqrs.append(max(float(q3 - q1), 1e-3))
            w = (np.asarray(iqrs) / sum(iqrs)) if groups else None
            self._fams.append((np.asarray(d["all"]), groups, w))
        sizes = np.array([len(a) for a, _, _ in self._fams], dtype=float)
        p = sizes ** self.alpha
        self._pf = p / p.sum()
        self._prepared_for = len(records)
        print(f"[FamilyAssaySampler] {len(self._fams)} families, "
              f"{sum(1 for _, g, _ in self._fams if g)} with assay groups, alpha={self.alpha}",
              flush=True)

    def sample(self, records: List[Record], random: RandomState) -> Iterator[Sample]:
        if self._prepared_for != len(records):
            self._prepare(records)

        def emit(i: int) -> Sample:
            rec = records[int(i)]
            chains = [c for c in rec.chains if c.valid]
            interfaces = [j for j in rec.interfaces if j.valid]
            return Sample(record=replace(rec, chains=chains, interfaces=interfaces))

        while True:
            allidx, groups, w = self._fams[random.choice(len(self._fams), p=self._pf)]
            if groups:
                a = groups[random.choice(len(groups), p=w)]
                for i in random.choice(a, size=self.group_size,
                                       replace=len(a) < self.group_size):
                    yield emit(i)
            else:
                # keep batches aligned: a family without assay groups still emits a
                # full group, drawn uniformly within the family
                for i in random.choice(allidx, size=self.group_size,
                                       replace=len(allidx) < self.group_size):
                    yield emit(i)
