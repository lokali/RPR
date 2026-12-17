#!/usr/bin/env python
"""Join the unified peptide pool with MSA availability and v4 reuse -> manifest_v6_final.

WHAT THIS REPRODUCES
--------------------
  <root>/finetune/peptide_ft6/manifest_v6_final.json   60,964 pairs
  the v6 working manifest every later stage is built on (``build_fam_fasta.py``,
  ``merge_v6.py``, ``build_target_v7.py``, ``audit_dropped.py``).  It is the
  undocumented join that turned the raw 104,686-row peptide pool into the 60,964
  pairs actually featurised.

THE RULE (inferred by diffing input against output, then verified exactly)
-------------------------------------------------------------------------
1. HEAVY-ATOM BOUND.  Keep a row iff ``n_heavy > 50`` on the deposited SMILES --
   i.e. at least 51 heavy atoms.  This is the only row filter: 104,686 -> 60,964,
   matching the output exactly.  Nothing is dropped for qualifier (the output
   still holds 7,841 ">" and 1,471 "<" rows), for label, or for MSA availability.
   ``n_heavy`` is read from the pool as deposited; the re-count after boltz's own
   ``standardize()`` is a separate audit (``heavy_after_std.py``), not a filter.
2. NUMBERING.  Surviving rows keep their pool order and get ``v6_id =
   "v6_%06d" % position``; ``pid = "p6_" + sha1(protein_seq)[:10]`` keys the
   protein across the project.
3. MSA AVAILABILITY.  ``a3m`` is the alignment already on disk for that protein,
   or null.  The map is rebuilt by reading the query sequence (first record, gaps
   stripped, upper-cased) of every ``_keep/msa_a3m/*.a3m``: 1,085 alignments, of
   which 1,011 proteins appear in the pool, covering 52,592 of the 60,964 pairs.
   The remaining 8,372 pairs carry ``a3m: null`` and are what
   ``20_chunk_msa_fasta.py`` later sends to the MSA array job.
4. v4 REUSE.  A pair already featurised for v4 keeps its v4 record name
   (train_/val_/test_/ood_/ta_) instead of a ``v6_`` name, so nothing on disk has
   to be renamed; it gets ``origin: "v4"`` and ``emb_src`` pointing at the v4
   embedding, and ``origin: "v6"`` otherwise.  A v4 name is reusable only if its
   embedding actually exists -- 17,549 of the 18,255 v4 records -- which is why
   736 pairs that do match a v4 record still get a ``v6_`` name.  Matching is on
   (protein_seq, SMILES), one v4 name consumed per pair, in v4 manifest order
   (train, then val, then test, then the 15 ``ta_`` records that exist as
   embeddings but not in the v4 manifest, read from their yaml).

INPUTS
------
  <root>/finetune/peptides/unified_peptides.json              104,686 pooled rows
  <root>/finetune/_keep/msa_a3m/*.a3m                         1,085 alignments
  <root>/finetune/peptide_ft4/manifest.json                   18,255 v4 records
  <root>/finetune/peptide_ft4/infer_all/consolidated/embeddings/embeddings_*.npz
                                   17,549 symlinks -> the v4 shard that holds each
  <root>/finetune/peptide_ft4/infer_all/consolidated/yamls/<name>.yaml
                                   only for embeddings absent from the v4 manifest

OUTPUT RECORD
-------------
  protein_seq, pid, smiles, label_log_uM, qualifier, source, uniprot, n_heavy,
  pep_len, a3m, origin[, emb_src], v6_id

VERIFY
------
  PY=<root>/../conda/envs/boltz/bin/python
  $PY 15_build_manifest_v6.py --verify
  $PY 15_build_manifest_v6.py --out /tmp/manifest_v6_final.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import sys

DEFAULT_ROOT = "./rpr_work"
MIN_HEAVY_EXCLUSIVE = 50  # keep n_heavy > 50


# ------------------------------------------------------------------ MSA lookup
def a3m_index(keep_dir: str) -> dict:
    """query sequence -> absolute path of its alignment."""
    idx = {}
    for path in sorted(glob.glob(os.path.join(keep_dir, "*.a3m"))):
        with open(path) as fh:
            fh.readline()                      # ">query"
            seq = fh.readline().strip()
        idx.setdefault(seq.replace("-", "").upper(), os.path.abspath(path))
    return idx


# -------------------------------------------------------------- v4 reuse pool
def _yaml_seq_smiles(path: str):
    """Pull (sequence, smiles) out of a boltz input yaml without a yaml parser."""
    seq = smiles = None
    for line in open(path):
        s = line.strip()
        if s.startswith("sequence:") and seq is None:
            seq = s.split(":", 1)[1].strip().strip("'\"")
        elif s.startswith("smiles:") and smiles is None:
            smiles = s.split(":", 1)[1].strip().strip("'\"")
    return seq, smiles


def v4_pool(root: str):
    """(seq, smiles) -> deque of reusable v4 names, plus name -> embedding path."""
    ft4 = os.path.join(root, "finetune", "peptide_ft4")
    emb_dir = os.path.join(ft4, "infer_all", "consolidated", "embeddings")

    emb = {}
    for path in sorted(glob.glob(os.path.join(emb_dir, "embeddings_*.npz"))):
        name = os.path.basename(path)[len("embeddings_"):-len(".npz")]
        # the consolidated directory is symlinks into the per-shard prediction
        # dirs; emb_src in the published manifest is that shard path
        emb[name] = os.path.realpath(path)

    man4 = json.load(open(os.path.join(ft4, "manifest.json")))
    pool = collections.defaultdict(collections.deque)
    claimed = set()
    for part in ("train", "val", "test"):
        for rec in man4.get(part, []):
            if rec["name"] in emb:
                pool[(rec["seq"], rec["smiles"])].append(rec["name"])
                claimed.add(rec["name"])

    # embeddings that exist but are not listed in the v4 manifest (the 15 "ta_"
    # target-analog records); recover their identity from the stored input yaml
    yml_dir = os.path.join(ft4, "infer_all", "consolidated", "yamls")
    for name in sorted(set(emb) - claimed):
        seq, smiles = _yaml_seq_smiles(os.path.join(yml_dir, f"{name}.yaml"))
        if seq and smiles:
            pool[(seq, smiles)].append(name)
    return pool, emb


# -------------------------------------------------------------------- the join
def build(root: str) -> dict:
    pool_rows = json.load(open(
        os.path.join(root, "finetune", "peptides", "unified_peptides.json")))
    a3m = a3m_index(os.path.join(root, "finetune", "_keep", "msa_a3m"))
    reuse, emb = v4_pool(root)

    kept = [r for r in pool_rows if (r.get("n_heavy") or 0) > MIN_HEAVY_EXCLUSIVE]
    out = {}
    for i, r in enumerate(kept):
        v6_id = "v6_%06d" % i
        seq, smi = r["protein_seq"], r["smiles"]
        name = reuse[(seq, smi)].popleft() if reuse.get((seq, smi)) else v6_id
        rec = {
            "protein_seq": seq,
            "pid": "p6_" + hashlib.sha1(seq.encode()).hexdigest()[:10],
            "smiles": smi,
            "label_log_uM": r.get("label_log_uM"),
            "qualifier": r.get("qualifier"),
            "source": r.get("source"),
            "uniprot": r.get("uniprot"),
            "n_heavy": r.get("n_heavy"),
            "pep_len": r.get("pep_len"),
            "a3m": a3m.get(seq),
            "origin": "v4" if name != v6_id else "v6",
        }
        if name != v6_id:
            rec["emb_src"] = emb[name]
        rec["v6_id"] = v6_id
        out[name] = rec

    assert len(out) == len(kept), "two pairs collided on one record name"
    return out


# ---------------------------------------------------------------------- verify
def verify(root: str, built: dict) -> bool:
    path = os.path.join(root, "finetune", "peptide_ft6", "manifest_v6_final.json")
    if not os.path.exists(path):
        print(f"{path} MISSING"); print("VERIFY: FAIL"); return False
    disk = json.load(open(path))

    ok = True
    print(f"records (rebuilt / published) : {len(built)} / {len(disk)}")
    same_ids = set(built) == set(disk)
    print(f"record id sets identical      : {'yes' if same_ids else 'NO'}")
    if not same_ids:
        only_a, only_b = sorted(set(built) - set(disk)), sorted(set(disk) - set(built))
        print(f"    only rebuilt ({len(only_a)}): {only_a[:5]}")
        print(f"    only published ({len(only_b)}): {only_b[:5]}")
        ok = False
    else:
        bad = [k for k in built if built[k] != disk[k]]
        print(f"records with differing fields : {len(bad)}")
        if bad:
            k = bad[0]
            diff = [f for f in set(built[k]) | set(disk[k])
                    if built[k].get(f) != disk[k].get(f)]
            print(f"    e.g. {k}: {[(f, built[k].get(f), disk[k].get(f)) for f in diff][:3]}")
            ok = False
        byte_same = (json.dumps(built).encode() == open(path, "rb").read())
        print(f"byte-for-byte identical       : {'yes' if byte_same else 'no'}")

    for tag, n in (("v4", 17549), ("v6", 43415)):
        got = sum(1 for v in built.values() if v["origin"] == tag)
        mark = "ok" if got == n else "MISMATCH"
        print(f"origin={tag:<3} {got:>6} (published {n})  {mark}")
        ok = ok and mark == "ok"
    with_a3m = sum(1 for v in built.values() if v["a3m"])
    mark = "ok" if with_a3m == 52592 else "MISMATCH"
    print(f"pairs with an alignment       : {with_a3m} (published 52592)  {mark}")
    ok = ok and mark == "ok"
    print("VERIFY: PASS" if ok else "VERIFY: FAIL")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=None, help="write the rebuilt manifest here")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)

    built = build(args.root)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(built, fh)
        print(f"wrote {len(built)} records to {args.out}")
    if args.verify:
        return 0 if verify(args.root, built) else 1
    if not args.out:
        print(f"{len(built)} records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
