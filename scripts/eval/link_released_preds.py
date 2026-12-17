#!/usr/bin/env python
"""Turn the released ``eval/`` tree into a ``--pred-dir`` for make_main_table.py.

The data release ships the predictions behind Table 3, so the table can be checked
without a GPU.  They are stored the way the runs produced them --

    eval/<run>/<eval set>/s<step>.json      one file per checkpoint, all steps kept
    eval/<run>/selection.json               which step protocol IV selected
    eval/theta0/theta0_<eval set>.json      the pretrained head, which has no run

-- whereas ``make_main_table.py`` looks for ``<method>_<eval set>.json`` in one flat
directory, which is what ``pipeline.sh`` stage 4 writes.  This script links the one
selected step of each run into that layout:

    python scripts/eval/link_released_preds.py --release $RPR_DATA/eval --out /tmp/preds
    RPR_DATA=... python scripts/eval/make_main_table.py --pred-dir /tmp/preds --check

Each run directory holds every step that stage 2 predicted, not just the selected one,
so ``--step`` can pin a different checkpoint to see how much the selection rule matters.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

# The run directories carry the names the experiments ran under; the table is indexed by
# the method keys of scripts/train/train.sh.  This is the only place the two meet.
RUN_TO_METHOD = {
    "seed_eq_target_2027": "ft",
    "seed_eq_l2sp_2027": "l2sp",
    "seed_eq_ewc_lam2_2027": "ewc",
    "seed_distill_2027": "od",
    "seed_replay_2027": "ur",
    "seed_agem_2027": "agem",
    "full_eq_rpr_eta04_seed2027": "rpr",
    "p8_sourceonly_seed2027": "sourceonly",
}
SETS = ["source_test", "target_test_v8", "pb_PpI_ba", "pb_nc_PpI_ba"]

# selection.json records two rules.  The paper's protocol IV is the median within-family
# Spearman on the clean validation set, stored under "pertarget"; "auc" is the pooled
# alternative, kept for the appendix and never used for Table 3.
RULE = "pertarget"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True,
                    help="the eval/ directory of the data release")
    ap.add_argument("--out", required=True, help="prediction directory to build")
    ap.add_argument("--rule", default=RULE, choices=["pertarget", "auc"],
                    help="which selection rule to honour (default: the paper's)")
    ap.add_argument("--step", type=int, default=None,
                    help="ignore selection.json and link this step for every run")
    ap.add_argument("--copy", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    n, missing = 0, []

    for run, method in sorted(RUN_TO_METHOD.items()):
        d = os.path.join(a.release, run)
        if not os.path.isdir(d):
            missing.append(run)
            continue
        if a.step is not None:
            step = a.step
        else:
            sel = json.load(open(os.path.join(d, "selection.json")))["selected"]
            step = sel[a.rule] if isinstance(sel, dict) else sel
        for s in SETS:
            src = os.path.join(d, s, f"s{step}.json")
            dst = os.path.join(a.out, f"{method}_{s}.json")
            if not os.path.exists(src):
                missing.append(f"{run}/{s}/s{step}.json")
                continue
            if os.path.lexists(dst):
                os.remove(dst)
            shutil.copy2(src, dst) if a.copy else os.symlink(os.path.abspath(src), dst)
            n += 1
        print(f"{method:<11} <- {run}  step {step}")

    # theta_0 has no training run and no selection: one file per set, as predicted.
    t0 = os.path.join(a.release, "theta0")
    for s in SETS:
        src = os.path.join(t0, f"theta0_{s}.json")
        dst = os.path.join(a.out, f"theta0_{s}.json")
        if not os.path.exists(src):
            missing.append(f"theta0/theta0_{s}.json")
            continue
        if os.path.lexists(dst):
            os.remove(dst)
        shutil.copy2(src, dst) if a.copy else os.symlink(os.path.abspath(src), dst)
        n += 1
    print(f"{'theta0':<11} <- theta0/  (pretrained, no checkpoint)")

    print(f"\n{n} prediction files in {a.out}")
    if missing:
        print(f"{len(missing)} missing: {missing[:6]}{' ...' if len(missing) > 6 else ''}")
        print("make_main_table.py --allow-partial will skip the affected rows.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
