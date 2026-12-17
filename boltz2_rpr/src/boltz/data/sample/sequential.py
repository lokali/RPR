"""Deterministic enumeration of a record list, for reference passes.

Every other sampler here draws indefinitely at random, which is right for training
but wrong for the theta_0 loss cache: that pass has to visit each record once.  With
replacement, covering N records needs about N*ln(N) draws -- 157k for the 16,175
source training records, against 16,175 here -- and the entry script's early-stop on
coverage never fires within a sensible walltime.

Records are yielded in manifest order, then the cycle repeats so the dataset's
``next()`` never raises inside a DataLoader worker.  A caller that stops after N
samples therefore sees each record exactly once.

Two slicings keep parallel readers disjoint:
* THETA0_SHARD / THETA0_NSHARD (env) split the list across independent jobs.
* DataLoader workers each receive a forked copy of the generator; without a split
  every worker enumerates the same order, so each record is featurized num_workers
  times and all but one copy are discarded.  The generator body runs lazily on the
  first next(), i.e. inside the worker, where get_worker_info() is available.
"""
import os
from dataclasses import replace
from typing import Iterator, List

from numpy.random import RandomState
from torch.utils.data import get_worker_info

from boltz.data.types import Record
from boltz.data.sample.sampler import Sample, Sampler


def shard_slice(records: List[Record]) -> List[Record]:
    """The records this job owns under THETA0_SHARD/THETA0_NSHARD (all if unset)."""
    k = int(os.environ.get("THETA0_SHARD", 0))
    n = int(os.environ.get("THETA0_NSHARD", 1))
    return records[k::n]


class SequentialSampler(Sampler):
    """Yield each record once, in order, cycling afterwards."""

    def sample(self, records: List[Record], random: RandomState) -> Iterator[Sample]:
        """Iterate the records deterministically; `random` is accepted but unused."""
        records = shard_slice(records)
        info = get_worker_info()
        if info is not None and info.num_workers > 1:
            records = records[info.id::info.num_workers]
        while True:
            for record in records:
                chains = [c for c in record.chains if c.valid]
                interfaces = [i for i in record.interfaces if i.valid]
                yield Sample(record=replace(record, chains=chains,
                                            interfaces=interfaces))
