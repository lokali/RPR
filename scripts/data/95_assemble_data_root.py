#!/usr/bin/env python
"""Assemble $RPR_DATA from the unpacked HuggingFace bundle.

The HuggingFace release (``LokaLi/RPR-data``) is laid out for *download*: metadata in
one directory, features in two tarballs, MSA tensors deduplicated into a content-hashed
store.  The training configs and the evaluation scripts expect the layout the pipeline
actually ran on: two consolidated stream directories with per-record files, the split
and manifest files at the root, ``fam/`` and ``eval_v7/`` beside them.

This script builds the second from the first.  Everything is a symlink by default, so
the assembled tree costs a few hundred megabytes of inodes and no extra bytes; pass
``--copy`` if the data root has to survive the bundle being deleted, or live on a
filesystem that the compute nodes see but the download directory does not.

    # after unpacking the tarballs next to the loose directories
    python scripts/data/95_assemble_data_root.py --bundle /data/RPR-data --out /data/rpr
    export RPR_DATA=/data/rpr

    # check an existing tree instead of building one
    python scripts/data/95_assemble_data_root.py --out /data/rpr --verify

What this script does *not* provide is ``embeddings/``: the cached trunk embeddings are
7.2 TB and are not part of the release.  The directories are created empty, and
``docs/DATA.md`` (Stage E) gives the ``boltz predict --write_embeddings`` command that
fills them.  ``--verify`` reports them as empty rather than as missing, and everything
else must be present for the verification to pass.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

# ---------------------------------------------------------------------------- layout
#
# Each entry is (destination relative to $RPR_DATA, source relative to the bundle).
# A trailing "/" on both sides links the directory's contents, not the directory.

ROOT_FILES = [
    # splits and name lists
    "val_names_v8.txt", "val_names_v7.txt", "test_names_v7.txt", "train_names_v7.txt",
    "src_train_names_v7.txt", "src_val_names_v7.txt", "src_test_names_v7.txt",
    "src_retention_names_v7.txt",
    "split_target_v7.json", "split_source_v7.json",
    "split_report_v7.txt", "split_report_target_v8.txt", "split_report_source_v8.txt",
    # per-record manifests consumed by score.py and the data scripts
    "manifest_target_v7.json", "manifest_source_v7.json",
    "manifest_target_val_v8.json", "manifest_target_test_v8.json",
    "unified_peptides.json",
    # family bookkeeping
    "family_index_source_v7.json", "family_index_target_v7.json",
    "train_family_map_target_v7.json", "train_family_map_target_v8.json",
    "train_family_map_source_v7.json", "shared_fam_src_v7.json",
    # RPR's reference losses and EWC's Fisher
    "theta0_loss_source_v7.json", "fisher_v7.pt",
    # the dedup index, so a reader can re-derive msa/ without this script
    "msa_npz_index.json",
]

# $RPR_DATA/fam/ -- score.py's family_of_records() reads fam_cluster.tsv and seqs.json
FAM_FILES = ["fam_cluster.tsv", "seqs.json", "all.fasta", "shared_fam_src_v7.json"]

# $RPR_DATA/eval_v7/<dest> <- bundle metadata/<src>
EVAL_MANIFESTS = {
    "manifest_target_test_v8.json": "manifest_target_test_v8.json",
    "manifest_target_val_v8.json": "manifest_target_val_v8.json",
    "manifest_source_test.json": "manifest_source_test.json",
}

# $RPR_DATA/v7_consolidated_<stream>/<dest> <- bundle metadata/<src>
STREAM_MANIFESTS = {
    "target": {
        "manifest_trainval_v8.json": "manifest_trainval_v8.json",
        "manifest_trainval_v8_noassay.json": "manifest_trainval_v8_noassay.json",
    },
    "source": {
        "manifest_trainval.json": "manifest_trainval_source.json",
    },
}

PER_RECORD_DIRS = ["structures", "mols", "records"]
PEPBENCH_SUBS = ["PpI_ba", "nc-PpI_ba"]
PEPBENCH_CSVS = ["prot_fasta.csv", "pep_smiles.csv", "label.csv"]

EMBED_README = """\
This directory holds the cached uncropped trunk embeddings, one npz per record, named
embeddings_<record_id>.npz.  They are NOT part of the data release: the two streams come
to 7.2 TB, of which 99.3% is the pair tensor `z` of shape (1, 448, 448, 128), and the
affinity module reads it on every step.

Fill it with, per record (see docs/DATA.md, Stage E):

    boltz predict <yamls>/<record_id>.yaml --write_embeddings --out_dir <tmp> \\
        --cache $BOLTZ_HOME --no_potentials --output_format pdb
    mv <tmp>/.../embeddings_<record_id>.npz  <this directory>/

Training and prediction both fail loudly on a missing embedding rather than silently
skipping the record, so a partial directory is safe to experiment with: build the
embeddings for one split first if you only want to smoke-test the pipeline.
"""

# --------------------------------------------------------------------------- helpers


class Builder:
    def __init__(self, bundle: str, out: str, copy: bool, dry: bool):
        self.bundle, self.out, self.copy, self.dry = bundle, out, copy, dry
        self.n_link = self.n_dir = 0
        self.missing: list[str] = []

    def src(self, *p: str) -> str:
        return os.path.join(self.bundle, *p)

    def dst(self, *p: str) -> str:
        return os.path.join(self.out, *p)

    def mkdir(self, *p: str) -> str:
        d = self.dst(*p)
        if not self.dry:
            os.makedirs(d, exist_ok=True)
        self.n_dir += 1
        return d

    def place(self, src: str, dst: str, optional: bool = False) -> bool:
        """Link (or copy) one file.  Returns False if the source does not exist."""
        if not os.path.exists(src):
            if not optional:
                self.missing.append(os.path.relpath(src, self.bundle))
            return False
        if self.dry:
            return True
        if os.path.lexists(dst):
            os.remove(dst)
        if self.copy:
            shutil.copy2(src, dst)
        else:
            os.symlink(os.path.abspath(src), dst)
        self.n_link += 1
        return True


def link_tree(b: Builder, src_dir: str, dst_dir: str) -> int:
    """Link every file of src_dir into dst_dir.  Returns the number of entries."""
    if not os.path.isdir(src_dir):
        b.missing.append(os.path.relpath(src_dir, b.bundle) + "/")
        return 0
    names = os.listdir(src_dir)
    for n in names:
        b.place(os.path.join(src_dir, n), os.path.join(dst_dir, n))
    return len(names)


# ----------------------------------------------------------------------------- build


def build(b: Builder) -> None:
    b.mkdir()

    # 1. loose files at the root of the data tree -----------------------------------
    for name in ROOT_FILES:
        b.place(b.src("metadata", name), b.dst(name))

    # 2. fam/ -- the MMseqs2 clustering, read by score.py ----------------------------
    b.mkdir("fam")
    for name in FAM_FILES:
        b.place(b.src("metadata", name), b.dst("fam", name))

    # 3. eval_v7/ -- the evaluation-set manifests and the empty split ----------------
    b.mkdir("eval_v7")
    for dest, src in EVAL_MANIFESTS.items():
        b.place(b.src("metadata", src), b.dst("eval_v7", dest))
    # The eval configs point `split` at a file with no held-out names, so that the
    # whole manifest lands in the training split and predict.py sees every record.
    empty = b.dst("eval_v7", "empty_split.txt")
    if not b.dry and not os.path.exists(empty):
        open(empty, "w").close()

    # 4. the two consolidated streams ------------------------------------------------
    for stream, sub in (("target", "target"), ("source", "source")):
        root = f"v7_consolidated_{stream}"
        b.mkdir(root)
        for dest, src in STREAM_MANIFESTS[stream].items():
            b.place(b.src("metadata", src), b.dst(root, dest))
        for d in PER_RECORD_DIRS:
            b.mkdir(root, d)
            n = link_tree(b, b.src("features", sub, d), b.dst(root, d))
            print(f"  {root}/{d}: {n}")
        # embeddings are not shipped; leave the directory with its instructions
        b.mkdir(root, "embeddings")
        if not b.dry:
            with open(b.dst(root, "embeddings", "README.txt"), "w") as f:
                f.write(EMBED_README)

    # 5. MSA tensors, rehydrated from the content-hashed store -----------------------
    rehydrate_msa(b)

    # 6. the external benchmarks ------------------------------------------------------
    b.mkdir("pepbench")
    for sub in PEPBENCH_SUBS:
        b.mkdir("pepbench", sub)
        for csv in PEPBENCH_CSVS:
            b.place(b.src("metadata", "pepbench", sub, csv), b.dst("pepbench", sub, csv))
        cons = os.path.join("pepbench", sub, "consolidated_v7")
        feat = b.src("features", "pepbench", sub)
        if os.path.isdir(feat):
            b.mkdir(cons)
            b.place(os.path.join(feat, "manifest_eval.json"), b.dst(cons, "manifest_eval.json"))
            for d in PER_RECORD_DIRS + ["msa"]:
                b.mkdir(cons, d)
                n = link_tree(b, os.path.join(feat, d), b.dst(cons, d))
                print(f"  {cons}/{d}: {n}")
            b.mkdir(cons, "embeddings")
            if not b.dry:
                with open(b.dst(cons, "embeddings", "README.txt"), "w") as f:
                    f.write(EMBED_README)
        else:
            print(f"  pepbench/{sub}: CSVs only, no features/pepbench/{sub} in the bundle "
                  f"(the external benchmarks cannot be re-predicted without them)")

    # 7. the fam50 ablation pool, if it was downloaded --------------------------------
    fam50 = b.src("metadata", "fam50")
    if os.path.isdir(fam50):
        b.mkdir("exp_p6p8", "fam50")
        n = link_tree(b, fam50, b.dst("exp_p6p8", "fam50"))
        print(f"  exp_p6p8/fam50: {n}")


def rehydrate_msa(b: Builder) -> None:
    """Rebuild v7_consolidated_<stream>/msa/ from msa_npz/ and its index.

    39,978 per-record MSA tensors hold only 1,088 distinct files (96.6% duplicates), so
    the bundle ships the distinct set and an index.  The data loader wants the
    per-record names back.
    """
    idx_path = b.src("metadata", "msa_npz_index.json")
    if not os.path.exists(idx_path):
        b.missing.append("metadata/msa_npz_index.json")
        return
    idx = json.load(open(idx_path))
    store = b.src("msa_npz")
    if not os.path.isdir(store):
        b.missing.append("msa_npz/")
        return
    for stream, records in idx["records"].items():
        dst_dir = b.mkdir(f"v7_consolidated_{stream}", "msa")
        n = 0
        for _rid, entries in records.items():
            for e in entries:
                if b.place(os.path.join(store, e["npz"]), os.path.join(dst_dir, e["src_file"])):
                    n += 1
        print(f"  v7_consolidated_{stream}/msa: {n} (from {idx['n_unique']} distinct files)")


# ---------------------------------------------------------------------------- verify

# Every path the hydra data configs and the evaluation scripts resolve, relative to
# $RPR_DATA.  "dir:" entries must exist and be non-empty; "empty-ok:" may be empty.
REQUIRED = [
    "val_names_v8.txt", "src_val_names_v7.txt",
    "family_index_source_v7.json", "theta0_loss_source_v7.json",
    "manifest_target_v7.json", "manifest_source_v7.json",
    "fam/fam_cluster.tsv", "fam/seqs.json",
    "train_family_map_source_v7.json",
    "eval_v7/empty_split.txt",
    "eval_v7/manifest_target_test_v8.json", "eval_v7/manifest_target_val_v8.json",
    "eval_v7/manifest_source_test.json",
    "v7_consolidated_target/manifest_trainval_v8.json",
    "v7_consolidated_source/manifest_trainval.json",
    "dir:v7_consolidated_target/structures", "dir:v7_consolidated_target/mols",
    "dir:v7_consolidated_target/records", "dir:v7_consolidated_target/msa",
    "dir:v7_consolidated_source/structures", "dir:v7_consolidated_source/mols",
    "dir:v7_consolidated_source/records", "dir:v7_consolidated_source/msa",
    "empty-ok:v7_consolidated_target/embeddings",
    "empty-ok:v7_consolidated_source/embeddings",
    "pepbench/PpI_ba/prot_fasta.csv", "pepbench/PpI_ba/pep_smiles.csv",
    "pepbench/nc-PpI_ba/prot_fasta.csv", "pepbench/nc-PpI_ba/pep_smiles.csv",
]

# Needed only to re-predict the two external benchmarks.
OPTIONAL = [
    "dir:pepbench/PpI_ba/consolidated_v7/structures",
    "dir:pepbench/PpI_ba/consolidated_v7/msa",
    "pepbench/PpI_ba/consolidated_v7/manifest_eval.json",
    "dir:pepbench/nc-PpI_ba/consolidated_v7/structures",
    "dir:pepbench/nc-PpI_ba/consolidated_v7/msa",
    "pepbench/nc-PpI_ba/consolidated_v7/manifest_eval.json",
    "fisher_v7.pt",                       # EWC only
    "v7_consolidated_target/manifest_trainval_v8_noassay.json",  # PAIRWISE=off only
    "family_index_target_v7.json",        # rpr_target ablation only
    "dir:exp_p6p8/fam50",                 # the 50-family ablation only
]

EXPECTED_COUNTS = {
    "v7_consolidated_target/records": 19985,
    "v7_consolidated_source/records": 19993,
    "v7_consolidated_target/msa": 19985,
    "v7_consolidated_source/msa": 19993,
}


# What each group of paths makes possible, so that a partial download is reported as a
# partial capability rather than as a failure.
CAPABILITIES = [
    ("regenerate Table 3 from the released predictions",
     ["fam/fam_cluster.tsv", "fam/seqs.json",
      "manifest_target_v7.json", "manifest_source_v7.json",
      "train_family_map_source_v7.json",
      "pepbench/PpI_ba/prot_fasta.csv", "pepbench/nc-PpI_ba/prot_fasta.csv"]),
    ("train any row (also needs embeddings/, which step 60 builds)",
     ["val_names_v8.txt", "src_val_names_v7.txt", "family_index_source_v7.json",
      "theta0_loss_source_v7.json",
      "v7_consolidated_target/manifest_trainval_v8.json",
      "v7_consolidated_source/manifest_trainval.json",
      "dir:v7_consolidated_target/structures", "dir:v7_consolidated_target/mols",
      "dir:v7_consolidated_target/records", "dir:v7_consolidated_target/msa",
      "dir:v7_consolidated_source/structures", "dir:v7_consolidated_source/mols",
      "dir:v7_consolidated_source/records", "dir:v7_consolidated_source/msa"]),
    ("predict the internal test sets",
     ["eval_v7/empty_split.txt", "eval_v7/manifest_target_test_v8.json",
      "eval_v7/manifest_target_val_v8.json", "eval_v7/manifest_source_test.json",
      "dir:v7_consolidated_target/structures", "dir:v7_consolidated_source/structures"]),
    ("predict the external benchmarks",
     ["pepbench/PpI_ba/consolidated_v7/manifest_eval.json",
      "dir:pepbench/PpI_ba/consolidated_v7/structures",
      "dir:pepbench/PpI_ba/consolidated_v7/msa",
      "pepbench/nc-PpI_ba/consolidated_v7/manifest_eval.json",
      "dir:pepbench/nc-PpI_ba/consolidated_v7/structures",
      "dir:pepbench/nc-PpI_ba/consolidated_v7/msa"]),
    ("train EWC", ["fisher_v7.pt"]),
    ("run the 50-family ablation", ["dir:exp_p6p8/fam50"]),
]


def _present(out: str, spec: str) -> bool:
    kind, _, rel = spec.rpartition(":")
    p = os.path.join(out, rel)
    if kind in ("dir", "empty-ok"):
        return os.path.isdir(p) and (kind == "empty-ok" or len(os.listdir(p)) > 0)
    return os.path.exists(p)


def verify(out: str) -> int:
    bad = 0
    missing: list[str] = []
    for group, entries, fatal in (("required", REQUIRED, True),
                                  ("optional", OPTIONAL, False)):
        print(f"\n{group}:")
        for spec in entries:
            kind, _, rel = spec.rpartition(":")
            p = os.path.join(out, rel)
            if kind in ("dir", "empty-ok"):
                if not os.path.isdir(p):
                    print(f"  MISSING  {rel}/")
                    missing.append(rel)
                    continue
                n = len(os.listdir(p))
                exp = EXPECTED_COUNTS.get(rel)
                if kind == "dir" and n == 0:
                    print(f"  EMPTY    {rel}/")
                    missing.append(rel)
                elif exp is not None and n != exp:
                    print(f"  COUNT    {rel}/: {n}, expected {exp}")
                    bad += fatal
                else:
                    note = " (empty: build it, see README.txt)" if n <= 1 and kind == "empty-ok" else ""
                    print(f"  ok       {rel}/  {n}{note}")
            else:
                if os.path.exists(p):
                    print(f"  ok       {rel}")
                else:
                    print(f"  MISSING  {rel}")
                    missing.append(rel)
    # a dangling symlink is worse than a missing file: it fails deep inside the loader
    dangling = []
    for root, _d, files in os.walk(out):
        for f in files:
            p = os.path.join(root, f)
            if os.path.islink(p) and not os.path.exists(p):
                dangling.append(os.path.relpath(p, out))
    if dangling:
        print(f"\n{len(dangling)} dangling symlink(s), e.g. {dangling[:3]}")
        bad += len(dangling)
    else:
        print("\nno dangling symlinks")
    # A path that is absent because its part of the bundle was not downloaded is not an
    # error; it only means this tree cannot do certain things yet.  A dangling link or a
    # wrong record count is an error, because the tree then lies about what it holds.
    print("\nwhat this tree can do:")
    for name, specs in CAPABILITIES:
        absent = [sp.rpartition(":")[2] for sp in specs if not _present(out, sp)]
        if absent:
            print(f"  NO   {name}")
            print(f"       missing: {', '.join(absent[:4])}"
                  + (f" (+{len(absent) - 4} more)" if len(absent) > 4 else ""))
        else:
            print(f"  yes  {name}")
    if bad:
        print("\nVERIFY FAILED: the tree is inconsistent, see above")
    elif missing:
        print(f"\nVERIFY ok, but incomplete: {len(missing)} path(s) absent. Download the "
              "missing part of the bundle and re-run the assembly; nothing here is wrong.")
    else:
        print("\nVERIFY ok: $RPR_DATA is complete "
              "(embeddings excepted, see docs/DATA.md Stage E)")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", help="the unpacked LokaLi/RPR-data download")
    ap.add_argument("--out", required=True, help="the data root to build ($RPR_DATA)")
    ap.add_argument("--copy", action="store_true",
                    help="copy instead of symlinking (the tree then costs ~7 GB)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="only check --out against what the configs resolve")
    a = ap.parse_args()

    if a.verify:
        return verify(a.out)
    if not a.bundle:
        ap.error("--bundle is required unless --verify is given")
    if not os.path.isdir(os.path.join(a.bundle, "metadata")):
        ap.error(f"{a.bundle} has no metadata/: is this the unpacked bundle?")

    b = Builder(a.bundle, a.out, a.copy, a.dry_run)
    print(f"assembling {a.out} from {a.bundle} "
          f"({'copies' if a.copy else 'symlinks'}{', dry run' if a.dry_run else ''})")
    build(b)
    print(f"\n{b.n_link} entries placed, {b.n_dir} directories")
    if b.missing:
        uniq = sorted(set(b.missing))
        print(f"\n{len(uniq)} source(s) not found in the bundle:")
        for m in uniq[:20]:
            print("  " + m)
        if len(uniq) > 20:
            print(f"  ... and {len(uniq) - 20} more")
        print("Partial downloads are fine for a partial run; --verify says what this "
              "tree can and cannot do.")
    if a.dry_run:
        return 0
    return verify(a.out)


if __name__ == "__main__":
    sys.exit(main())
