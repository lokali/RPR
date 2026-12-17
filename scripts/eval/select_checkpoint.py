"""Protocol IV: pick one checkpoint per run from clean-validation-set predictions.

For each run, every retained checkpoint has already been predicted on the **complete**
target validation set with augmentation disabled (stage 2 of pipeline.sh).  This module
scores those prediction files and selects, per run, the checkpoint with the highest
median within-family Spearman correlation over families with at least ten labelled
records.  The selected checkpoint is then used unchanged on all four test sets.

Why not the in-training validation signal?  Training validates on 200 batches with the
pocket augmentation still on.  That signal is noisy enough that in the predecessor of
this pipeline it picked the wrong checkpoint for 10 of 11 methods.  Prediction on the
full validation set with augmentation off costs one extra pass per checkpoint and
removes that failure mode.

Why the per-family median rather than a pooled metric?  The selection statistic matches
the statistic the paper reports (Fam. rho).  Pooled correlations also fluctuate by about
4.5x across splits of this corpus, whereas the per-family median is stable.

Input files are named <run>_s<step>.json, e.g. `rpr_seed2027_s7760.json`, which is what
pipeline.sh stage 2 writes.  Output is {run: step} as JSON.

usage:
    python select_checkpoint.py --val-dir DIR [--out selection.json]
                                [--data-root DIR] [--min-family 10] [--min-records 100]
"""
import argparse
import collections
import glob
import json
import os
import sys
import warnings

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score import family_of_records, set_data_root  # noqa: E402


def family_median_rho(pred: dict, families: dict, min_family: int) -> float:
    """Median of the per-family Spearman over families with >= min_family records.

    This is the selection statistic of protocol IV.  Families whose correlation is
    undefined are dropped from the median rather than counted as zero: a family with a
    constant prediction or a constant label vector yields nan, and the nan filter below
    removes exactly those.
    """
    names = [n for n, v in pred.items() if v.get("label") is not None]
    y = np.array([pred[n]["label"] for n in names], float)
    q = np.array([pred[n]["pred"] for n in names], float)
    by_fam = collections.defaultdict(list)
    for i, n in enumerate(names):
        by_fam[families.get(n)].append(i)
    with warnings.catch_warnings():     # a constant family is expected; it becomes nan
        warnings.simplefilter("ignore")
        rhos = [spearmanr(q[v], y[v]).correlation
                for v in by_fam.values() if len(v) >= min_family]
    rhos = [r for r in rhos if r == r]          # drop nan
    return float(np.median(rhos)) if rhos else float("nan")


def select(val_dir: str, families: dict, min_family: int = 10,
           min_records: int = 100) -> tuple[dict, dict]:
    """Returns ({run: selected step}, {run: [(step, val score), ...]}).

    A prediction file with fewer than `min_records` labelled records is a partial or
    failed run and is skipped rather than allowed to win on a handful of records.
    An exactly equal score breaks toward the earlier step: the candidate list is sorted
    by step and max() keeps the first maximum.  (The original inline version iterated in
    glob order, where `s1000` sorts before `s776` lexicographically, so its tie-breaking
    was incidental; exact ties never occurred in the published runs.)
    """
    scored = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(val_dir, "*.json"))):
        base = os.path.basename(f)[:-len(".json")]
        if "_s" not in base:
            print(f"  skipping {base}: name is not <run>_s<step>")
            continue
        run, step = base.rsplit("_s", 1)
        try:
            step = int(step)
        except ValueError:
            print(f"  skipping {base}: step is not an integer")
            continue
        pred = json.load(open(f))
        labelled = [n for n, v in pred.items() if v.get("label") is not None]
        if len(labelled) < min_records:
            print(f"  skipping {base}: only {len(labelled)} labelled records")
            continue
        rho = family_median_rho(pred, families, min_family)
        if rho == rho:
            scored[run].append((step, rho))
    selection = {}
    for run, cands in sorted(scored.items()):
        cands.sort()
        best = max(cands, key=lambda t: t[1])
        selection[run] = best[0]
        steps = [s for s, _ in cands]
        print(f"  {run:24s} candidates {steps} -> step {best[0]} "
              f"(validation per-family median rho {best[1]:.3f})")
    return selection, dict(scored)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--val-dir", required=True,
                    help="directory of <run>_s<step>.json validation predictions")
    ap.add_argument("--out", default=None,
                    help="where to write {run: step} (default: <val-dir>/../selection.json)")
    ap.add_argument("--scores-out", default=None,
                    help="optional path for the full {run: [[step, rho], ...]} table")
    ap.add_argument("--data-root", default=os.environ.get("RPR_DATA"),
                    help="released data tree, for the family map (default: $RPR_DATA)")
    ap.add_argument("--min-family", type=int, default=10,
                    help="minimum labelled records for a family to enter the median")
    ap.add_argument("--min-records", type=int, default=100,
                    help="minimum labelled records for a prediction file to be considered")
    a = ap.parse_args()
    set_data_root(a.data_root)

    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.val_dir)), "selection.json")
    families = family_of_records("target")
    selection, scored = select(a.val_dir, families, a.min_family, a.min_records)
    if not selection:
        raise SystemExit(f"no usable validation predictions in {a.val_dir}")
    with open(out, "w") as f:
        json.dump(selection, f, indent=1)
    if a.scores_out:
        with open(a.scores_out, "w") as f:
            json.dump({k: [list(t) for t in v] for k, v in scored.items()}, f, indent=1)
    print(f"selected {len(selection)} run(s) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
