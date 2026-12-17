"""Step 04 -- filter PDBBind for peptide ligands (target stream, structure-backed).

WHAT THIS STEP DOES
    Reads the LigUnity project's released PDBBind table (train_label_pdbbind_seq.json),
    which carries protein sequence, ligand SMILES and pAffinity per complex, and keeps
    the peptide-like ligands under the same operational definition as steps 02-03:
    >= 3 amide bonds, 500 <= MW <= 3000, >= 30 heavy atoms.  These records come *with*
    an experimental structure, which is why the appendix includes PDBBind at all: it
    keeps the benchmark from being narrower than it needs to be, and structure-backed
    records win ties during assay normalisation (step 06).

    Affinity convention: the table stores act = pAffinity = -log10(Kd / M), so the
    nanomolar value is value_nM = 10^(9 - act).

INPUTS
    --in   train_label_pdbbind_seq.json (LigUnity PDBBind table; may be given more
           than once).  PDBBind's own terms require registration, so only derived
           records are redistributed -- see 01_download_databases.sh.

OUTPUTS
    --out  pdbbind_peptides.json (default $RPR_WORK/peptides/pdbbind_peptides.json)

EXPECTED RECORD COUNTS
    1,702 peptide pairs over 714 proteins.  PDBBind contributes 1.1% of the final
    target stream.

WHERE IT RUNS / COST
    One CPU task, a couple of minutes, < 4 GB RAM.

RUN
    python scripts/data/04_extract_pdbbind_peptides.py \
        --in  $PDBBIND_JSON \
        --out $RPR_WORK/peptides/pdbbind_peptides.json
"""
import argparse
import os
import json
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")
DEFAULT_SRC = os.environ.get(
    "PDBBIND_JSON",
    "./rpr_work/raw/pdbbind/train_label_pdbbind_seq.json")

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--in", dest="srcs", action="append", default=None,
                help="LigUnity PDBBind json; repeatable (default: $PDBBIND_JSON)")
ap.add_argument("--out", dest="out", default=None,
                help="output JSON; default <root>/peptides/pdbbind_peptides.json")
args = ap.parse_args()

SRCS = [Path(p) for p in (args.srcs or [DEFAULT_SRC])]
OUTFILE = Path(args.out) if args.out else Path(args.root) / "peptides" / "pdbbind_peptides.json"
OUTFILE.parent.mkdir(parents=True, exist_ok=True)

AA = set("ACDEFGHIKLMNPQRSTVWY")
AMIDE = Chem.MolFromSmarts("C(=O)N")
MIN_AMIDE, MIN_MW, MAX_MW, MIN_HA = 3, 500.0, 3000.0, 30

kept, seen = [], set()
n_lig = 0
for src in SRCS:
    if not src.exists(): continue
    d = json.load(open(src))
    for e in d:
        seq = (e.get("sequence") or "").strip().upper()
        if not (20 <= len(seq) <= 2000) or not set(seq) <= AA: continue
        unip = e.get("uniprot", ""); pockets = e.get("pockets", [])
        for lg in e.get("ligands", []):
            n_lig += 1
            smi = (lg.get("smi") or "").strip()
            act = lg.get("act")
            if not smi or not isinstance(act, (int, float)): continue
            if smi.count("C(=O)N")+smi.count("NC(=O)")+smi.count("C(N)=O") < MIN_AMIDE: continue
            m = Chem.MolFromSmiles(smi)
            if m is None: continue
            n_amide = len(m.GetSubstructMatches(AMIDE))
            if n_amide < MIN_AMIDE: continue
            mw = Descriptors.MolWt(m); ha = m.GetNumHeavyAtoms()
            if not (MIN_MW <= mw <= MAX_MW and ha >= MIN_HA): continue
            rings = m.GetRingInfo().AtomRings()
            max_ring = max((len(r) for r in rings), default=0)
            csmi = Chem.MolToSmiles(m)
            key = (csmi, seq)
            if key in seen: continue
            seen.add(key)
            value_nM = 10 ** (9 - float(act))
            kept.append({
                "smiles": csmi, "protein_seq": seq,
                "exp_value_nM": value_nM, "qualifier": "=", "exp_type": "pAff(PDBBind)",
                "ligand_mw": round(mw, 2), "n_heavy": ha, "n_amide": n_amide,
                "max_ring": max_ring, "macrocycle": max_ring >= 12,
                "uniprot": unip, "pmid": "", "pdb": ",".join(pockets[:4]),
                "target_name": "", "organism": "", "has_structure": True,
            })

json.dump(kept, open(OUTFILE, "w"))
from collections import Counter
n_macro = sum(k["macrocycle"] for k in kept)
print(f"PDBBind peptides kept: {len(kept)} (from {n_lig} ligands)")
print(f"unique proteins: {len(set(k['protein_seq'] for k in kept))}")
print(f"macrocycles: {n_macro}")
print("saved ->", OUTFILE)
