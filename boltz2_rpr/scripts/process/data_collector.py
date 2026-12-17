import os
from pathlib import Path
import shutil
import argparse
import json

parser = argparse.ArgumentParser(description="Consolidate scattered Boltz inference outputs into a single directory.")
parser.add_argument("inference_dir",    type=Path, help="Root directory containing boltz inference output folder")
parser.add_argument("yaml_dir", type=Path, help="Directory containing per-complex YAML input files (with affinity values)")
args = parser.parse_args()

INFERENCE_DIR = args.inference_dir
ORIGINAL_YAML_DIR = args.yaml_dir

# NO CHANGE NEEDED BELOW HERE
CONSOLIDATED_DIR = INFERENCE_DIR / "consolidated"

STRUCTURES_DIR = CONSOLIDATED_DIR / "structures"
RECORDS_DIR    = CONSOLIDATED_DIR / "records"
MSA_DIR        = CONSOLIDATED_DIR / "msa"
MOLS_DIR       = CONSOLIDATED_DIR / "mols"
EMBEDDINGS_DIR = CONSOLIDATED_DIR / "embeddings"
YAMLS_DIR      = CONSOLIDATED_DIR / "yamls"



for d in [STRUCTURES_DIR, RECORDS_DIR, MSA_DIR, MOLS_DIR, EMBEDDINGS_DIR, YAMLS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def copy_n(src: Path, dst: Path):
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.abspath(src), dst)  # symlink to avoid doubling large embeddings


print(f"Consolidating results into: {CONSOLIDATED_DIR}")

# Copy predictions: structures + embeddings
for pred_dir in INFERENCE_DIR.glob("boltz_results_*/predictions/*"):
    if not pred_dir.is_dir():
        continue
    record_id = pred_dir.name
    copy_n(pred_dir / f"pre_affinity_{record_id}.npz", STRUCTURES_DIR / f"pre_affinity_{record_id}.npz")
    copy_n(pred_dir / f"embeddings_{record_id}.npz",   EMBEDDINGS_DIR / f"embeddings_{record_id}.npz")

# Copy processed data: records / msa / mols / manifest
for proc_dir in INFERENCE_DIR.glob("boltz_results_*/processed"):
    if not proc_dir.is_dir():
        continue
    for f in (proc_dir / "records").glob("*.json"):
        copy_n(f, RECORDS_DIR / f.name)
    for f in proc_dir.glob("*.json"):
        copy_n(f, CONSOLIDATED_DIR / f.name)
    for f in (proc_dir / "msa").glob("*.npz"):
        copy_n(f, MSA_DIR / f.name)
    for f in (proc_dir / "mols").glob("*.pkl"):
        copy_n(f, MOLS_DIR / f.name)

# Copy original YAMLs ----
for yaml_file in ORIGINAL_YAML_DIR.glob("*.yaml"):
    copy_n(yaml_file, YAMLS_DIR / f"{yaml_file.stem}.yaml")

print("Done.")

# Sharded Boltz runs each contain a shard-local manifest.json. Symlinking the
# first one silently drops all other shards, so construct a separate complete
# manifest from the consolidated per-record JSON files. Keep manifest.json
# untouched for backwards compatibility and make consumers opt in explicitly.
manifest_all = CONSOLIDATED_DIR / "manifest_all.json"
manifest_tmp = CONSOLIDATED_DIR / "manifest_all.json.tmp"
count = 0
with manifest_tmp.open("w") as out:
    out.write('{"records":[')
    for record_file in sorted(RECORDS_DIR.glob("*.json")):
        record_id = record_file.stem
        if not (STRUCTURES_DIR / f"pre_affinity_{record_id}.npz").exists():
            continue
        if not (EMBEDDINGS_DIR / f"embeddings_{record_id}.npz").exists():
            continue
        if count:
            out.write(",")
        with record_file.open() as src:
            json.dump(json.load(src), out, separators=(",", ":"))
        count += 1
    out.write("]}")
manifest_tmp.replace(manifest_all)
print(f"Wrote {manifest_all} with {count} complete records.")

# trainingv3 loads target_dir/manifest.json; the sharded runs leave a stray
# manifest.json symlink pointing at ONE shard (drops all other shards + val
# records). Point manifest.json at the complete manifest so training sees every
# record and validation gets its held-out split.
default_manifest = CONSOLIDATED_DIR / "manifest.json"
if default_manifest.exists() or default_manifest.is_symlink():
    default_manifest.unlink()
default_manifest.symlink_to("manifest_all.json")
print(f"Linked {default_manifest} -> manifest_all.json")
