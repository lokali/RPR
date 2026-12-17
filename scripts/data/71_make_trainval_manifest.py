"""Step 71 -- restrict each stream's manifest to train + val.

WHAT THIS STEP DOES
    DatasetConfig.split names the *validation* records; everything else in the manifest
    becomes training.  Pointing it at val_names alone would therefore sweep the test set
    -- and the 26 pairs excluded for overlapping the external benchmark -- into training.
    Writing a manifest that holds only train and val makes that impossible: the trainer
    cannot load a record that is not there.

    Asserts that nothing outside train+val survived, and reports any train or val record
    that has no consolidated entry (i.e. whose embedding is missing).

INPUTS
    <root>/peptide_ft6/v7_consolidated_<stream>/manifest_all.json  (step 70)
    <root>/peptide_ft6/split_<stream>_v7.json                      (step 36, or step 40
                                                                    for the target stream)

OUTPUTS
    <root>/peptide_ft6/v7_consolidated_<stream>/manifest_trainval.json

EXPECTED RECORD COUNTS
    target  manifest_all ~19,959 -> trainval 18,091 (train 16,304 + val 1,787),
            test 1,868 excluded
    source  manifest_all ~19,993 -> trainval 18,084 (train 16,175 + val 1,909),
            test 1,909 excluded

WHERE IT RUNS / COST
    One CPU task, seconds.

RUN
    python scripts/data/71_make_trainval_manifest.py --root $RPR_WORK
"""
import argparse
import json
import os
from pathlib import Path

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--in", dest="indir", default=None,
                help="directory holding the splits and the consolidated trees; "
                     "default <root>/peptide_ft6")
args = ap.parse_args()

P6 = str(Path(args.indir) if args.indir else Path(args.root) / "peptide_ft6")

for stream in ("target", "source"):
    C = f"{P6}/v7_consolidated_{stream}"
    split = json.load(open(f"{P6}/split_{stream}_v7.json"))
    keep = set(split["train"]) | set(split["val"])
    allrec = json.load(open(f"{C}/manifest_all.json"))["records"]
    recs = [r for r in allrec if r["id"] in keep]
    have = {r["id"] for r in recs}
    json.dump({"records": recs}, open(f"{C}/manifest_trainval.json", "w"))

    miss_tr = [n for n in split["train"] if n not in have]
    miss_va = [n for n in split["val"] if n not in have]
    leaked  = [r["id"] for r in recs if r["id"] not in keep]
    assert not leaked, f"{stream}: {len(leaked)} records outside train+val"
    print(f"{stream}: manifest_all {len(allrec)} -> trainval {len(recs)}  "
          f"(train {len(split['train'])} missing {len(miss_tr)}, "
          f"val {len(split['val'])} missing {len(miss_va)}, "
          f"test {len(split['test'])} excluded)")
    if miss_tr[:3] or miss_va[:3]:
        print(f"   missing examples: {(miss_tr + miss_va)[:5]}")
