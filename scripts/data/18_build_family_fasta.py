"""Step 18 -- one FASTA of target proteins plus every source protein with a usable assay.

WHAT THIS STEP DOES
    Clustering both sides together at 30% identity is the only way to ask the question
    the proxy actually has to answer: which of the families that fine-tuning will disturb
    can be rehearsed at all, and how many source proteins that takes.  Alignment
    availability is deliberately ignored here -- compute cost should not decide which
    families exist.

    A source protein is admitted if it carries at least one single-protein assay with
    >= 10 compounds, scanning the step-11/13 JSONL directly.  The heavy-atom window
    15-45 and the "=" qualifier requirement are the small-molecule side of the proxy:
    the rehearsal set must look like the corpus Boltz-2's affinity head was fitted on,
    and a censored value cannot enter a difference.

    The output FASTA names target proteins T00000.. and source proteins S00000.., so
    step 30's MMseqs2 cluster table can be split back into the two sides by prefix.

INPUTS
    --in          manifest_v6_FINAL.json from step 16 (the target protein side)
    --normalized  directory holding chembl34_stage1.jsonl.gz and
                  bindingdb_stage1.jsonl.gz from steps 11 and 13

OUTPUTS
    <fam-dir>/all.fasta             the joint FASTA that step 30 clusters
    <fam-dir>/seqs.json             {"tgt": [...], "src": [...]} -- the index each
                                    T/S identifier refers to
    <fam-dir>/src_assay_counts.json per source protein, how many usable assays it has

EXPECTED RECORD COUNTS
    844 target proteins; 3,522 source proteins carrying at least one single-protein
    assay of >= 10 compounds.  Clustering those 4,366 sequences at 30% identity
    (--min-seq-id 0.3 -c 0.5 --cov-mode 1, the flags of Boltz-2 Appendix D.2.1) puts the
    target in 358 families, of which 248 yield source assays that pass the A.2.1
    hit-to-lead criteria -- so 107 families (30.1%) cannot be rehearsed at all.

WHERE IT RUNS / COST
    One CPU task, ~40 min streaming the two gzipped JSONLs, ~20 GB RAM.

RUN
    python scripts/data/18_build_family_fasta.py \
        --in         $RPR_WORK/peptide_ft6/manifest_v6_FINAL.json \
        --normalized $RPR_WORK/proxy_data/normalized \
        --out        $RPR_WORK/peptide_ft6/fam
"""
import argparse
import os
import gzip, json, collections
from pathlib import Path

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--in", dest="inp", default=None,
                help="step-16 manifest; default <root>/peptide_ft6/manifest_v6_FINAL.json")
ap.add_argument("--normalized", default=None,
                help="step-11/13 output directory; default <root>/proxy_data/normalized")
ap.add_argument("--out", dest="out", default=None,
                help="family directory to write; default <root>/peptide_ft6/fam")
args = ap.parse_args()

B = Path(args.root)
INP = Path(args.inp) if args.inp else B / "peptide_ft6/manifest_v6_FINAL.json"
NORM = Path(args.normalized) if args.normalized else B / "proxy_data/normalized"
FAM = Path(args.out) if args.out else B / "peptide_ft6/fam"
FAM.mkdir(parents=True, exist_ok=True)

man = json.load(open(INP))
tgt = sorted({v["protein_seq"] for v in man.values()})

assay = collections.defaultdict(list)
for f in ("bindingdb_stage1.jsonl.gz", "chembl34_stage1.jsonl.gz"):
    with gzip.open(NORM / f, "rt") as fh:
        for line in fh:
            try: r = json.loads(line)
            except Exception: continue
            hv = r.get("heavy_atoms") or 0
            if not (15 <= hv <= 45) or r.get("qualifier") != "=": continue
            s = r.get("protein_sequence"); a = r.get("assay_id") or r.get("doi")
            if s and a is not None: assay[(f[0], a)].append(s)

src = collections.Counter()
for k, seqs in assay.items():
    u = set(seqs)
    if len(seqs) >= 10 and len(u) == 1:      # single-protein assay with >=10 compounds
        src[next(iter(u))] += 1
print(f"target proteins {len(tgt)}; source proteins with a usable assay {len(src)}")

with open(FAM / "all.fasta", "w") as f:
    for i, s in enumerate(tgt): f.write(f">T{i:05d}\n{s}\n")
    for j, s in enumerate(sorted(src)): f.write(f">S{j:05d}\n{s}\n")
json.dump({"tgt": tgt, "src": sorted(src)}, open(FAM / "seqs.json", "w"))
json.dump({s: c for s, c in src.items()}, open(FAM / "src_assay_counts.json", "w"))
