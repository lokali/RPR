"""Step 81 -- union the four theta_0 shard caches into theta0_loss_source_v7.json.

WHAT THIS STEP DOES
    Writes the merged file only when every source-train id is covered, because the
    trainer silently treats an uncovered id as baseline 0 (the absolute-loss variant).
    Otherwise prints INCOMPLETE_SHARDS so the driver can resubmit just those tasks; a
    resubmitted task resumes from its own JSON.

    Three exit codes, so a driver script can act on them:
      0  THETA0 OK      -- merged file published
      1  INCOMPLETE_SHARDS <k...>  -- resubmit those array tasks
      2  THETA0 FAIL    -- every shard finished its slice yet train ids are missing,
                           i.e. the slices do not cover src_train (filters dropped
                           records), so resubmitting would not help

INPUTS
    --in    directory holding theta0_loss_source_v7_sh{0..N-1}.json and their .ids
            (default <root>/peptide_ft6/theta0_sh)
    --names src_train_names_v7.txt from step 36
            (default <root>/peptide_ft6/src_train_names_v7.txt)

OUTPUTS
    --out   theta0_loss_source_v7.json, written atomically
            (default <root>/peptide_ft6/theta0_loss_source_v7.json).  This is the file
            DatasetConfig.theta0_loss_path points at; RPR requires it.

EXPECTED RECORD COUNTS
    16,175 ids, matching src_train_names_v7.txt exactly.

WHERE IT RUNS / COST
    One CPU task, seconds.

RUN
    python scripts/data/81_merge_theta0_losses.py --root $RPR_WORK
"""
import argparse
import json, os, sys
from pathlib import Path

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--in", dest="shard_dir", default=None,
                help="shard directory; default <root>/peptide_ft6/theta0_sh")
ap.add_argument("--names", default=None,
                help="source train name list; default <root>/peptide_ft6/src_train_names_v7.txt")
ap.add_argument("--out", dest="out", default=None,
                help="merged output; default <root>/peptide_ft6/theta0_loss_source_v7.json")
ap.add_argument("--nshard", type=int, default=4, help="number of shards (default 4)")
args = ap.parse_args()

P6 = Path(args.root) / "peptide_ft6"
SHARD_DIR = str(Path(args.shard_dir) if args.shard_dir else P6 / "theta0_sh")
NAMES = str(Path(args.names) if args.names else P6 / "src_train_names_v7.txt")
DST = str(Path(args.out) if args.out else P6 / "theta0_loss_source_v7.json")
N = args.nshard

st = set(open(NAMES).read().split())

merged, expected, incomplete = {}, set(), []
for k in range(N):
    out = f"{SHARD_DIR}/theta0_loss_source_v7_sh{k}.json"
    try:
        ids = set(json.load(open(out + ".ids")))
    except Exception:
        ids = None
    try:
        got = json.load(open(out))
    except Exception:
        got = {}
    if ids is None:
        print(f"shard {k}: no id list (task never reached setup)")
        incomplete.append(k); continue
    expected |= ids
    lack = ids - set(got)
    print(f"shard {k}: {len(ids & set(got))}/{len(ids)} covered")
    if lack:
        incomplete.append(k)
    for i, v in got.items():
        if i in merged and merged[i] != v:
            print(f"  WARNING {i} has two different losses across shards")
        merged[i] = v

if incomplete:
    print("INCOMPLETE_SHARDS " + " ".join(map(str, incomplete)))
    sys.exit(1)

lack = st - set(merged)
print(f"merged {len(merged)} ids; src_train {len(st)}; uncovered {len(lack)}; "
      f"shard lists == src_train: {expected == st}")
if lack:
    # every shard finished its slice, yet train ids are missing: the slices do not
    # cover src_train (filters dropped records), so resubmitting would not help
    print("THETA0 FAIL", sorted(lack)[:10])
    sys.exit(2)
json.dump(merged, open(DST + ".tmp", "w"))
os.replace(DST + ".tmp", DST)
print(f"THETA0 OK -> {DST}")
