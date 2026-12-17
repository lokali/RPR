"""Step 90 -- write Boltz YAMLs for both PepBenchmark regression subsets.

WHAT THIS STEP DOES
    PepBenchmark standardises 35 peptide datasets; only its PepPI group measures
    peptide-protein binding, and only two of that group's three datasets are regression
    sets -- PpI_ba (1,433 pairs on -lg M) and nc-PpI_ba (277).  Both are taken; neither
    is chosen for how it scores.  The binary PpI set is not a valid target for a
    regression head.

    Each subset's three CSVs are *parallel single-column* files: row i of
    prot_fasta.csv / pep_smiles.csv / label.csv is one pair.  The script asserts they
    agree in length.

    A3M INDEXING ACROSS EVERY TREE, NOT ONE DIRECTORY: the dedicated PpI_ba MSA run
    covers only 906 of its 1,086 proteins; the other 180 already have alignments from
    earlier runs, and nc-PpI_ba is served entirely by its own chunk tree.  Indexing a
    single directory would silently drop 303 PpI_ba pairs, so the index is built from the
    query sequence of every a3m on disk.

    LABEL CONVENTION -- THE SIGN MATTERS: label.csv stores pAff (= -log10(Kd/M); larger
    is stronger), while the training label and the target manifest use log10(IC50/uM)
    (smaller is stronger).  The relation is exact: log10(uM) = 6 - pAff.  (nc-PpI_ba's
    meta.json has both columns and verifies it: 6 - 6.508638 = -0.5086 = label_log_uM.)
    Without the conversion the correlation on PepBenchmark flips sign outright and the
    RMSE is meaningless.

INPUTS
    <pepbench>/{PpI_ba,nc-PpI_ba}/{prot_fasta,pep_smiles,label}.csv
    --a3m-tree  (repeatable) directories searched recursively for *.a3m

OUTPUTS
    <pepbench>/{PpI_ba,nc-PpI_ba}/yamls_v7/<subset>_<i>.yaml

EXPECTED RECORD COUNTS
    PpI_ba 1,433 pairs, nc-PpI_ba 277 pairs.  Pairs whose protein has no alignment are
    skipped and counted.  Of these, PpI_ba contains no ring of twelve or more atoms and
    nc-PpI_ba only 22.7%, so neither is a macrocycle benchmark -- they test whether
    adaptation carries to peptide chemistry outside the macrocycle window.

WHERE IT RUNS / COST
    One CPU task, ~10 min (reading the first two lines of every a3m on disk).

RUN
    python scripts/data/90_prep_pepbench.py --root $RPR_WORK
"""
import argparse
import csv, glob, os
from pathlib import Path

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")
# Relative to --root.  The first three are PepBenchmark's own alignment runs, the rest
# are the main pipeline's, kept because an alignment is valid for its query sequence
# wherever it was computed.
DEFAULT_A3M_TREES = [
    "pepbench/msa_v7",
    "pepbench/nc-PpI_ba/msa_chunks",
    "pepbench/msa_nc11",
    "_keep/msa_a3m",
    "peptide_ft6/msa_chunks",
    "msa_local/probe_msas_final",
]

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--in", dest="pepbench", default=None,
                help="PepBenchmark directory; default <root>/pepbench")
ap.add_argument("--a3m-tree", dest="a3m_trees", action="append", default=None,
                help="directory searched recursively for *.a3m, absolute or relative "
                     "to --root; repeatable")
ap.add_argument("--out", dest="out_name", default="yamls_v7",
                help="output subdirectory inside each subset (default yamls_v7)")
args = ap.parse_args()

B = str(Path(args.root))
PB = str(Path(args.pepbench) if args.pepbench else Path(B) / "pepbench")
TREES = [t if os.path.isabs(t) else f"{B}/{t}"
         for t in (args.a3m_trees or DEFAULT_A3M_TREES)]

def a3m_index():
    idx = {}
    for t in TREES:
        for p in glob.glob(f"{t}/**/*.a3m", recursive=True):
            try:
                with open(p) as fh:
                    fh.readline()              # header
                    q = fh.readline().strip()
            except OSError:
                continue
            if q:
                idx.setdefault(q, p)
    return idx

def main() -> None:
    idx = a3m_index()
    print(f"a3m index: {len(idx)} sequences", flush=True)
    for sub in ("PpI_ba", "nc-PpI_ba"):
        prot = [r["feature"] for r in csv.DictReader(open(f"{PB}/{sub}/prot_fasta.csv"))]
        smi  = [r["feature"] for r in csv.DictReader(open(f"{PB}/{sub}/pep_smiles.csv"))]
        lab  = [r["feature"] for r in csv.DictReader(open(f"{PB}/{sub}/label.csv"))]
        assert len(prot) == len(smi) == len(lab), f"{sub}: parallel CSVs disagree"
        # label.csv holds pAff (= -log10(Kd/M), larger is stronger), while the training
        # label and the target manifest hold log10(IC50/uM) (smaller is stronger).  The
        # relation is exact: log10(uM) = 6 - pAff.  (nc-PpI_ba's meta.json verifies it
        # with both columns: 6 - 6.508638 = -0.5086 = label_log_uM.)  Skip the
        # conversion and the correlation on pepbench flips sign and the RMSE is
        # meaningless.
        lab = [6.0 - float(v) for v in lab]
        out = f"{PB}/{sub}/{args.out_name}"
        os.makedirs(out, exist_ok=True)
        written = skipped = 0
        for i, (p, s, y) in enumerate(zip(prot, smi, lab)):
            msa = idx.get(p)
            if msa is None:
                skipped += 1
                continue
            rid = f"{sub.replace('-', '_')}_{i:05d}"
            with open(f"{out}/{rid}.yaml", "w") as fh:
                fh.write("version: 1\nsequences:\n"
                         f"  - protein:\n      id: A\n      sequence: {p}\n      msa: {msa}\n"
                         f"  - ligand:\n      id: B\n      smiles: '{s}'\n"
                         f"properties:\n  - affinity:\n      binder: B\n      value: {y}\n")
            written += 1
        print(f"{sub}: {written} yamls written, {skipped} skipped (no a3m) "
              f"of {len(prot)} pairs -> {out}", flush=True)

if __name__ == "__main__":
    main()
