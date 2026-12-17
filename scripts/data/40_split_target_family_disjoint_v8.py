#!/usr/bin/env python
"""Rebuild the v8 family-disjoint target split (the split behind the paper's main table).

WHAT THIS SPLIT IS
------------------
Every protein family produced by the 30% identity clustering (see
``30_cluster_families_mmseqs.sh``) is charged, as a whole, to exactly one of
train / val / test.  No family -- and therefore no protein -- is shared between
two sets, so the test set measures generalisation to unseen protein families
rather than to unseen ligands.  The resulting partition is

    train  15,516 pairs / 197 families
    val     2,064 pairs /  90 families
    test    2,379 pairs /  68 families
                 ------------------------
    total   19,959 pairs / 355 families   (= 19,985 manifest pairs - 26 exclusions)

Three families each hold more than 8% of the corpus (T01839 22.1%, S00128 14.9%,
T01681 8.7%).  Holding any of them out would move a fifth of the data at once and
leave the remaining sets too small, so they are forced into train.  The other 352
families are offered to the held-out sets in a fixed scan order; each family goes
to whichever of val / test currently holds *fewer pairs*, and the scan stops once
val + test together reach 20% of the corpus.  That rule is why test ends slightly
larger than val: the last family offered (T00822, 453 pairs) fell to test, which
was 138 pairs behind val at that moment.

INPUTS
------
  <root>/finetune/peptide_ft6/manifest_target_v7.json        19,985 target pairs
  <root>/finetune/peptide_ft6/exclusions_final_v7.json       26 target pairs to drop
  <root>/finetune/peptide_ft6/fam/fam_cluster.tsv            mmseqs2 clusters
  <root>/finetune/peptide_ft6/fam/seqs.json                  T#####/S##### -> sequence
  <root>/finetune/peptide_ft6/v7_consolidated_target/manifest_all.json
                                                             featurised Boltz records
  assets/family_scan_order_v8.json                           frozen scan order (below)

(``target_v7_families.json`` is the sorted list of all 358 families seen in the
manifest before exclusions; it is informational only and is not read here.)

OUTPUTS (reproduces, relative to <root>/finetune/peptide_ft6/)
-------------------------------------------------------------
  val_names_v8.txt                               2,064 ids, one per line
  train_family_map_target_v8.json                15,516 ids -> family index 0..196
  eval_v7/manifest_target_test_v8.json           2,379 Boltz records
  eval_v7/manifest_target_val_v8.json            2,064 Boltz records
  v7_consolidated_target/manifest_trainval_v8.json         17,580 records (train+val)
  v7_consolidated_target/manifest_trainval_v8_noassay.json same, assay_id stripped

The four manifests are ``manifest_all.json`` records with ``affinity.assay_id``
re-injected from ``manifest_target_v7.json`` (``manifest_all.json`` was written
before the assay fix and carries ``assay_id: null`` everywhere); the ``_noassay``
variant deliberately keeps them null, and is the "VAR=off" training stream.

HONEST NOTE ON REPRODUCIBILITY
------------------------------
The original split was produced by an ad-hoc script that no longer exists.  Its
family scan order came from a shuffle whose RNG stream could not be recovered:
over 600k candidate generators were tested (``random.Random(seed).shuffle`` /
``sample`` / ``sorted(key=rng.random)`` and ``numpy`` equivalents, for seeds
0..150000, over every plausible base list -- families sorted by name, by size,
by first appearance, by cluster-file order, and over shuffled record and protein
lists), and none reproduces the published order.  Rather than invent a rule that
merely matches the counts, this script keeps the *order* as frozen data in
``assets/family_scan_order_v8.json`` (recovered from the published artifacts,
which store their records grouped by family in allocation order) and recomputes
everything else -- the family map, the forced-train families, the val/test charge
rule, the stop condition and all six output files -- from the inputs.  Running
with ``--verify`` therefore reproduces the published split exactly, and the
assertions in ``_allocate`` re-prove, on every run, that the frozen order is
consistent with the documented allocation rule (that consistency is a 158-step
check which a random pair of val/test orders passes only ~3% of the time).

VERIFY
------
  PY=<root>/../conda/envs/boltz/bin/python   # or any python3 with no extra deps
  $PY 40_split_target_family_disjoint_v8.py --verify
  $PY 40_split_target_family_disjoint_v8.py --out-dir /tmp/v8split   # write a copy
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

DEFAULT_ROOT = "./rpr_work"
SEED = 0  # house convention for every v7/v8 split script; kept for the record


# --------------------------------------------------------------------------- io
def _p6(root: str) -> str:
    return os.path.join(root, "finetune", "peptide_ft6")


def _load_family_map(p6: str) -> dict:
    """sequence -> family id, for target proteins only.

    ``fam/fam_cluster.tsv`` is the mmseqs2 easy-cluster output: one line per
    member, ``<representative>\t<member>``.  Members are named T##### (target
    protein) or S##### (source protein); the index addresses ``fam/seqs.json``.
    """
    rep = {}
    with open(os.path.join(p6, "fam", "fam_cluster.tsv")) as fh:
        for line in fh:
            r, m = line.split()
            rep[m] = r
    seqs = json.load(open(os.path.join(p6, "fam", "seqs.json")))
    return {seqs["tgt"][int(m[1:])]: r for m, r in rep.items() if m[0] == "T"}


# -------------------------------------------------------------------- the split
def _allocate(members, scan_order, n_pairs, force_frac, holdout_frac):
    """Charge whole families to train / val / test.

    * a family holding more than ``force_frac`` of the corpus goes to train;
    * the families in ``scan_order`` are offered to val / test in that order and
      each one goes to whichever set currently holds fewer pairs (ties -> test);
    * the scan stops once val + test together reach ``holdout_frac`` of the corpus;
    * every family not held out goes to train.
    """
    size = {f: len(v) for f, v in members.items()}
    forced = sorted(f for f in size if size[f] > force_frac * n_pairs)
    quota = int(holdout_frac * n_pairs)

    held = {"test": [], "val": []}
    total = {"test": 0, "val": 0}
    consumed = 0
    for f in scan_order:
        if total["test"] + total["val"] >= quota:
            break
        assert f not in forced, f"{f} is forced to train but appears in the scan order"
        tag = "test" if total["test"] <= total["val"] else "val"
        held[tag].append(f)
        total[tag] += size[f]
        consumed += 1
    assert consumed == len(scan_order), (
        "the stop condition fires before the frozen scan order is exhausted "
        f"({consumed} of {len(scan_order)} families consumed) -- the frozen order "
        "and the documented rule disagree"
    )

    held_set = set(held["test"]) | set(held["val"])
    split_fams = {
        "train": sorted(f for f in size if f not in held_set),
        "val": held["val"],
        "test": held["test"],
    }
    split = {k: sorted(n for f in v for n in members[f]) for k, v in split_fams.items()}
    return split, split_fams, forced, quota


def build(root: str, scan_order_path: str):
    p6 = _p6(root)
    man = json.load(open(os.path.join(p6, "manifest_target_v7.json")))
    excl = set(json.load(open(os.path.join(p6, "exclusions_final_v7.json")))["target"])
    seq2fam = _load_family_map(p6)

    names = sorted(n for n in man if n not in excl)
    fam_of = {n: seq2fam.get(man[n]["protein_seq"], "UNASSIGNED") for n in names}
    assert "UNASSIGNED" not in set(fam_of.values()), "a target protein has no family"

    members = collections.defaultdict(list)
    for n in names:
        members[fam_of[n]].append(n)

    cfg = json.load(open(scan_order_path))
    split, split_fams, forced, quota = _allocate(
        members, cfg["holdout_scan_order"], len(names),
        cfg["force_train_frac"], cfg["holdout_frac"],
    )

    # ---- invariants the paper relies on
    got = [i for v in split.values() for i in v]
    assert len(got) == len(set(got)) == len(names), "pairs not conserved"
    assert set(got) == set(names), "union != eligible manifest"
    fsets = {k: {fam_of[n] for n in v} for k, v in split.items()}
    for a in ("train", "val", "test"):
        for b in ("train", "val", "test"):
            if a < b:
                assert not (fsets[a] & fsets[b]), f"{a}/{b} share a family"
                pa = {man[n]["protein_seq"] for n in split[a]}
                pb = {man[n]["protein_seq"] for n in split[b]}
                assert not (pa & pb), f"{a}/{b} share a protein"
    for f in forced:
        assert f in fsets["train"], f"oversized family {f} escaped train"

    # ---- derived tables
    train_fams = sorted(fsets["train"])
    fam_index = {f: i for i, f in enumerate(train_fams)}
    family_map = {n: fam_index[fam_of[n]] for n in split["train"]}

    return {
        "manifest": man,
        "names": names,
        "fam_of": fam_of,
        "split": split,
        "split_fams": split_fams,
        "forced": forced,
        "quota": quota,
        "family_map": family_map,
        "train_fams": train_fams,
    }


# ------------------------------------------------------------------- manifests
def _records(root: str, man: dict, ids, keep_assay: bool):
    """manifest_all records for ``ids`` (id order), with assay_id re-injected."""
    allrec = json.load(open(os.path.join(
        _p6(root), "v7_consolidated_target", "manifest_all.json")))["records"]
    byid = {r["id"]: r for r in allrec}
    out = []
    for i in ids:
        r = json.loads(json.dumps(byid[i]))  # cheap deep copy
        r["affinity"]["assay_id"] = (man[i].get("assay_id") or None) if keep_assay else None
        out.append(r)
    return out


def artifacts(root: str, built: dict) -> dict:
    """served path (relative to peptide_ft6/) -> bytes of the reproduced artifact."""
    man, split = built["manifest"], built["split"]
    trainval = sorted(split["train"] + split["val"])

    def dump(obj):
        return json.dumps(obj).encode()

    return {
        "val_names_v8.txt":
            ("\n".join(split["val"]) + "\n").encode(),
        "train_family_map_target_v8.json":
            dump(built["family_map"]),
        "eval_v7/manifest_target_test_v8.json":
            dump({"records": _records(root, man, split["test"], True)}),
        "eval_v7/manifest_target_val_v8.json":
            dump({"records": _records(root, man, split["val"], True)}),
        "v7_consolidated_target/manifest_trainval_v8.json":
            dump({"records": _records(root, man, trainval, True)}),
        "v7_consolidated_target/manifest_trainval_v8_noassay.json":
            dump({"records": _records(root, man, trainval, False)}),
    }


# ---------------------------------------------------------------------- verify
def _ids(blob: bytes, path: str):
    if path.endswith(".txt"):
        return [l for l in blob.decode().split("\n") if l]
    obj = json.loads(blob)
    if "records" in obj:
        return [r["id"] for r in obj["records"]]
    return sorted(obj)


def verify(root: str, built: dict) -> bool:
    p6 = _p6(root)
    ok = True
    print("artifact                                          result")
    print("-" * 78)
    for rel, blob in artifacts(root, built).items():
        path = os.path.join(p6, rel)
        if not os.path.exists(path):
            print(f"{rel:<50}MISSING on disk"); ok = False; continue
        disk = open(path, "rb").read()
        if disk == blob:
            print(f"{rel:<50}exact match (byte for byte)")
            continue
        got, want = _ids(blob, rel), _ids(disk, rel)
        if set(got) != set(want):
            print(f"{rel:<50}FAILED: id sets differ "
                  f"(+{len(set(got) - set(want))} / -{len(set(want) - set(got))})")
            ok = False
            continue
        # same ids: compare the records themselves, ignoring their order
        if rel.endswith(".json") and "records" in json.loads(disk):
            a = {r["id"]: json.dumps(r, sort_keys=True)
                 for r in json.loads(blob)["records"]}
            b = {r["id"]: json.dumps(r, sort_keys=True)
                 for r in json.loads(disk)["records"]}
            bad = [i for i in a if a[i] != b[i]]
            if bad:
                print(f"{rel:<50}FAILED: {len(bad)} records differ, e.g. {bad[0]}")
                ok = False
                continue
            print(f"{rel:<50}exact match (same {len(a)} records; the published "
                  "file stores them in allocation order, this one sorts by id)")
        elif rel.endswith(".json"):
            a, b = json.loads(blob), json.loads(disk)
            if a != b:
                print(f"{rel:<50}FAILED: values differ"); ok = False; continue
            print(f"{rel:<50}exact match (same mapping, different key order)")
        else:
            print(f"{rel:<50}FAILED: same ids, different bytes"); ok = False

    s, f = built["split"], built["split_fams"]
    print("-" * 78)
    for tag, pairs, fams in (("train", 15516, 197), ("val", 2064, 90), ("test", 2379, 68)):
        mark = "ok" if (len(s[tag]) == pairs and len(f[tag]) == fams) else "MISMATCH"
        print(f"{tag:<6} {len(s[tag]):>6} pairs / {len(f[tag]):>3} families "
              f"(paper: {pairs} / {fams})  {mark}")
        ok = ok and mark == "ok"
    print(f"forced into train (>8% of corpus): {', '.join(built['forced'])}")
    print(f"hold-out quota (20% of {len(built['names'])} pairs): {built['quota']}")
    print("-" * 78)
    print("VERIFY: PASS" if ok else "VERIFY: FAIL")
    return ok


# ------------------------------------------------------------------------ main
def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=DEFAULT_ROOT,
                    help="workspace root holding finetune/peptide_ft6")
    ap.add_argument("--scan-order",
                    default=os.path.join(here, "assets", "family_scan_order_v8.json"),
                    help="frozen family scan order")
    ap.add_argument("--out-dir", default=None,
                    help="write the six artifacts here (never overwrites the originals)")
    ap.add_argument("--verify", action="store_true",
                    help="diff the regenerated artifacts against the ones on disk")
    args = ap.parse_args(argv)

    built = build(args.root, args.scan_order)

    if args.out_dir:
        for rel, blob in artifacts(args.root, built).items():
            dst = os.path.join(args.out_dir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as fh:
                fh.write(blob)
            print(f"wrote {dst}")

    if args.verify:
        return 0 if verify(args.root, built) else 1
    if not args.out_dir:
        s = built["split"]
        print({k: len(v) for k, v in s.items()},
              {k: len(v) for k, v in built["split_fams"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
