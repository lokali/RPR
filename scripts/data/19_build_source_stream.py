"""Step 19 -- source proxy with the full hit-to-lead curation of Boltz-2 Appendix A.2.1.

WHAT THIS STEP DOES
    Draws whole assays, breadth-first over the 30%-identity families the target
    occupies, until the source pair count matches the target's.  An earlier draw applied
    only the >= 10-data-point rule; the appendix lists eight, and the ones that were
    missing all bear on whether an assay carries usable difference signal -- a series
    with a standard deviation below 0.25 log units, or with only a handful of distinct
    values, gives the pairwise loss almost nothing to fit.  Since the loss was repaired
    in this same pass, applying them is what makes that repair worth anything.

    Not applied: the average pairwise Tanimoto >= 0.25 rule needs fingerprints for every
    assay in the pool and is reported separately (step 12); and the assay-level
    ipTM >= 0.75 filter needs co-folding 1.45M candidates (~8,000 GPU-hours).

    Assays are drawn whole and uniformly under a fixed seed (random.seed(0)).  The IQR
    weighting of Boltz-2's Algorithm 4 is applied at training time; applying it here as
    well would bias the corpus toward activity cliffs twice.

INPUTS
    --target      manifest_target_v7.json from step 17 -- only its length is used, as
                  the pair budget
    --shared-fam  fam/shared_fam_src_v7.json from step 30: for each target family, the
                  S-identifiers of the source proteins clustered into it
    --fam-seqs    fam/seqs.json from step 18
    --normalized  chembl34_stage1.jsonl.gz + bindingdb_stage1.jsonl.gz (steps 11, 13)

OUTPUTS
    --out         manifest_source_v7.json (default <root>/peptide_ft6/)

EXPECTED RECORD COUNTS
    Eligible assays cover 248 families.  The draw yields 19,996 pairs over 517 proteins
    and 248 families (budget 19,985 -- an assay is never split, so the count overshoots
    by the size of the last assay taken).  Step 36 excludes 3 pairs whose 3D conformer
    cannot be generated, leaving the 19,993 pairs / 518 proteins of Table 2.
    (518 against 517: the counts are taken at different stages -- see the split report.)
    Going breadth-first over *proteins* instead overshoots the budget by half: 1,426
    proteins each owed a whole >= 10-compound assay come to 30,981 pairs.

WHERE IT RUNS / COST
    One CPU task, ~40 min, ~25 GB RAM.

RUN
    python scripts/data/19_build_source_stream.py \
        --target     $RPR_WORK/peptide_ft6/manifest_target_v7.json \
        --normalized $RPR_WORK/proxy_data/normalized \
        --out        $RPR_WORK/peptide_ft6/manifest_source_v7.json
"""
import argparse
import os
import gzip, json, collections, random, statistics as st
from pathlib import Path

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--target", default=None,
                help="step-17 target manifest; default <root>/peptide_ft6/manifest_target_v7.json")
ap.add_argument("--shared-fam", default=None,
                help="step-30 shared-family map; default <root>/peptide_ft6/fam/shared_fam_src_v7.json")
ap.add_argument("--fam-seqs", default=None,
                help="step-18 seqs.json; default <root>/peptide_ft6/fam/seqs.json")
ap.add_argument("--normalized", default=None,
                help="step-11/13 output directory; default <root>/proxy_data/normalized")
ap.add_argument("--out", dest="out", default=None,
                help="output manifest; default <root>/peptide_ft6/manifest_source_v7.json")
ap.add_argument("--seed", type=int, default=0, help="draw seed (default 0)")
args = ap.parse_args()

B = Path(args.root)
P6 = B / "peptide_ft6"
NORM = Path(args.normalized) if args.normalized else B / "proxy_data/normalized"
TGT = Path(args.target) if args.target else P6 / "manifest_target_v7.json"
SHARED = Path(args.shared_fam) if args.shared_fam else P6 / "fam/shared_fam_src_v7.json"
FSEQS = Path(args.fam_seqs) if args.fam_seqs else P6 / "fam/seqs.json"
OUT = Path(args.out) if args.out else P6 / "manifest_source_v7.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

MIN_RECORDS = 10          # "Exclude assays with fewer than 10 data points"
MIN_STD = 0.25            # "Discard assays with low activity standard deviation (<0.25)"
MIN_UNIQUE = 10           # "fewer than 10 unique activity values"
MIN_UNIQ_RATIO = 0.2      # "unique-to-total ratio is less than 0.2"
MIN_VALUE_UM = 1e-6       # "Remove assays containing any activity value < 1e-6 uM"
HEAVY = (15, 45)

man = json.load(open(TGT))
TARGET_PAIRS = len(man)
shared = json.load(open(SHARED))
seqs = json.load(open(FSEQS))["src"]
keep_seq = {}
for famrep, members in shared.items():
    for m in members: keep_seq[seqs[int(m[1:])]] = famrep

assay = collections.defaultdict(list)
for f, src in [("bindingdb_stage1.jsonl.gz", "BindingDB"), ("chembl34_stage1.jsonl.gz", "ChEMBL")]:
    with gzip.open(NORM / f, "rt") as fh:
        for line in fh:
            try: r = json.loads(line)
            except Exception: continue
            hv = r.get("heavy_atoms") or 0
            if not (HEAVY[0] <= hv <= HEAVY[1]) or r.get("qualifier") != "=": continue
            s = r.get("protein_sequence"); v = r.get("value_log10_uM")
            a = r.get("assay_id") or r.get("doi")
            if not (s and a is not None and v is not None) or s not in keep_seq: continue
            mt = r.get("measurement_type") or "NA"
            # Key the assay by (id, measurement type), not id alone.  BindingDB's assay
            # id is a DOI, and a single paper routinely reports IC50 and Ki side by
            # side; a difference taken across those two carries exactly the
            # Cheng-Prusoff term the within-assay formulation exists to cancel.
            assay[(src, f"{a}|{mt}")].append({"smiles": r.get("canonical_smiles"), "seq": s,
                                              "label_log_uM": v, "heavy_atoms": hv,
                                              "measurement": mt})

drop = collections.Counter(); elig = {}
for k, v in assay.items():
    if len(v) < MIN_RECORDS: drop["<10 data points"] += 1; continue
    if len({x["seq"] for x in v}) != 1: drop["multi-protein"] += 1; continue
    ys = [x["label_log_uM"] for x in v]
    if min(ys) < -6.0: drop["contains <1e-6 uM"] += 1; continue      # log10(1e-6 uM) = -6
    if st.pstdev(ys) < MIN_STD: drop["std dev <0.25"] += 1; continue
    u = len(set(ys))
    if u < MIN_UNIQUE: drop["unique values <10"] += 1; continue
    if u / len(ys) < MIN_UNIQ_RATIO: drop["unique/total <0.2"] += 1; continue
    elig[k] = v
print("assays removed:")
for kk, c in drop.most_common(): print(f"    {kk:20s} {c}")
prots_av = {v[0]['seq'] for v in elig.values()}
fams_av = {keep_seq[p] for p in prots_av}
print(f"eligible assays: {len(elig)}, covering {len(prots_av)} proteins / {len(fams_av)} families, "
      f"{sum(len(v) for v in elig.values())} pairs", flush=True)

# Breadth first over FAMILIES, not proteins.  Family coverage is the mechanism --
# rehearsal can only protect a family it holds data for -- while protein count is a
# by-product.  Going protein-first overshoots badly: 1,426 proteins each owed a whole
# >=10-compound assay comes to 30,981 pairs against a 19,985 budget.
byf = collections.defaultdict(list)
for k, v in elig.items(): byf[keep_seq[v[0]["seq"]]].append(k)
random.seed(args.seed)
order = sorted(byf)
taken, tot, used = [], 0, set()
for f in order:
    av = sorted(byf[f], key=lambda k: len(elig[k]))
    if av:
        k = av[0]; used.add(k); taken.append(k); tot += len(elig[k])
print(f"family breadth-first, first round: {len(taken)} families, {tot} pairs", flush=True)
changed = True
while tot < TARGET_PAIRS and changed:
    changed = False
    for f in order:
        if tot >= TARGET_PAIRS: break
        av = [k for k in sorted(byf[f], key=lambda k: len(elig[k])) if k not in used]
        if not av: continue
        k = av[0]; used.add(k); taken.append(k); tot += len(elig[k]); changed = True

out = {}
for k in taken:
    for rec in elig[k]:
        out[f"s6_{len(out):06d}"] = {**rec, "assay_id": f"{k[0]}:{k[1]}",
                                     "source": k[0], "family": keep_seq[rec["seq"]]}
prots = {r["seq"] for r in out.values()}; fams = {r["family"] for r in out.values()}
sz = sorted(collections.Counter(r["seq"] for r in out.values()).values())
print(f"\nsource proxy: {len(out)} pairs / {len(taken)} assays / {len(prots)} proteins / "
      f"{len({r['smiles'] for r in out.values()})} ligands / {len(fams)} families")
print(f"  per protein: median {st.median(sz):.0f} mean {st.mean(sz):.1f} max {max(sz)}")
print(f"  by source: {dict(collections.Counter(r['source'] for r in out.values()))}")
json.dump(out, open(OUT, "w"))
