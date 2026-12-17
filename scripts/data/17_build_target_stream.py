"""Step 17 -- restrict the target set to ligands that are genuinely macrocyclic.

WHAT THIS STEP DOES
    The filters up to now -- >= 3 amide bonds, 500 <= MW <= 3000, > 50 heavy atoms --
    select peptides, not macrocycles: 64% of the pool's ligands have a largest ring of
    1-7 atoms, i.e. a phenyl or piperidine substituent on a linear peptide.  A benchmark
    titled after macrocyclic peptides cannot be two thirds linear ones.  The
    >= 12-membered-ring bound is the standard definition in the beyond-rule-of-five
    literature, not a threshold chosen here, and the set it leaves is also closer to the
    clinical window.

    Applied last, as appendix step 8.  The record's provenance fields (max_ring, pmid,
    exp_type, source) are carried over from the merged pool at the same time, since
    this is the first step that joins the featurised manifest back to it.

INPUTS
    --in        manifest_v6_FINAL.json from step 16 (60,349 pairs)
    --pool      unified_peptides.json from step 06 (the macrocycle flag lives there)
    --families  <root>/peptide_ft6/fam/fam_cluster.tsv and fam/seqs.json from step 30,
                used only to report how many 30%-identity families the result occupies

OUTPUTS
    --out       manifest_target_v7.json (default <root>/peptide_ft6/)
                target_v7_families.json -- the sorted family representatives, which
                step 30/40 and the source draw of step 19 consume

EXPECTED RECORD COUNTS
    60,349 in -> 19,985 pairs out (40,364 removed as non-macrocyclic), over 844
    proteins and 10,442 distinct ligands in 358 families at 30% identity.
    Median largest-ring size 23.
    Step 36 then removes the 26 pairs overlapping the external benchmarks, giving the
    19,959 pairs / 837 proteins / 10,419 ligands / 355 families of Table 2.

WHERE IT RUNS / COST
    One CPU task, under a minute.

RUN
    python scripts/data/17_build_target_stream.py \
        --in   $RPR_WORK/peptide_ft6/manifest_v6_FINAL.json \
        --pool $RPR_WORK/peptides/unified_peptides.json \
        --out  $RPR_WORK/peptide_ft6/manifest_target_v7.json
"""
import argparse
import os
import json, collections, statistics as st
from pathlib import Path

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--in", dest="inp", default=None,
                help="step-16 manifest; default <root>/peptide_ft6/manifest_v6_FINAL.json")
ap.add_argument("--pool", default=None,
                help="step-06 merged pool; default <root>/peptides/unified_peptides.json")
ap.add_argument("--fam-dir", default=None,
                help="step-30 family directory; default <root>/peptide_ft6/fam")
ap.add_argument("--out", dest="out", default=None,
                help="output manifest; default <root>/peptide_ft6/manifest_target_v7.json")
ap.add_argument("--out-families", default=None,
                help="output family list; default <root>/peptide_ft6/target_v7_families.json")
args = ap.parse_args()

B = Path(args.root)
P6 = B / "peptide_ft6"
INP = Path(args.inp) if args.inp else P6 / "manifest_v6_FINAL.json"
POOL = Path(args.pool) if args.pool else B / "peptides/unified_peptides.json"
FAM = Path(args.fam_dir) if args.fam_dir else P6 / "fam"
OUT = Path(args.out) if args.out else P6 / "manifest_target_v7.json"
OUT_FAM = Path(args.out_families) if args.out_families else P6 / "target_v7_families.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

man = json.load(open(INP))
pool = {}
for r in json.load(open(POOL)):
    if r.get("protein_seq") and r.get("smiles"):
        pool[(r["protein_seq"], r["smiles"])] = r

keep, drop = {}, collections.Counter()
for n, v in man.items():
    r = pool.get((v["protein_seq"], v["smiles"]))
    if r is None:
        drop["no source record"] += 1; continue
    if r.get("macrocycle") is not True:
        drop["not macrocyclic (largest ring < 12)"] += 1; continue
    w = dict(v); w["max_ring"] = r.get("max_ring"); w["pmid"] = r.get("pmid")
    w["exp_type"] = r.get("exp_type"); w["source"] = r.get("source")
    keep[n] = w
for k, c in drop.most_common(): print(f"  removed {k}: {c}")
print(f"target stream: {len(keep)} pairs")
json.dump(keep, open(OUT, "w"))

rep = {}
for line in open(FAM / "fam_cluster.tsv"):
    a, b = line.split()[:2]; rep[b] = a
seqs = json.load(open(FAM / "seqs.json"))
tfam = {seqs["tgt"][int(m[1:])]: r for m, r in rep.items() if m[0] == "T"}
prots = {v["protein_seq"] for v in keep.values()}
fams = {tfam[p] for p in prots if p in tfam}
mr = [v["max_ring"] for v in keep.values() if v.get("max_ring")]
print(f"  proteins {len(prots)}, ligands {len({v['smiles_std'] for v in keep.values()})}, "
      f"families {len(fams)}")
print(f"  largest ring size: median {st.median(mr):.0f}, range {min(mr)}-{max(mr)}")
json.dump(sorted(fams), open(OUT_FAM, "w"))
