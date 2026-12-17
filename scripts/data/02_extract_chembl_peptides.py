"""Step 02 -- ChEMBL SQLite -> peptide-protein affinity pairs (target stream).

WHAT THIS STEP DOES
    Joins activities + compound_structures + target_dictionary + component_sequences,
    keeps SINGLE PROTEIN targets with Ki/Kd/IC50/EC50 reported in nM, then applies the
    RDKit peptide-like filter of Appendix "Data construction" step 1: >= 3 amide bonds
    and 500 <= MW <= 3000 (plus >= 30 heavy atoms as a cheap floor; Boltz-2's own > 50
    bound is applied later, in step 16, to the *standardized* molecule).  On a
    (canonical SMILES, protein sequence) collision the assay type with the higher
    thermodynamic priority wins -- Kd > Ki > IC50 > EC50 -- which is step 2 of the
    appendix list.  Deduplication against BindingDB happens in the merge step (06).

    NOTE ON THE ChEMBL RELEASE: this stream was extracted against ChEMBL **37**,
    whereas the small-molecule proxy of steps 11-13 uses the archived ChEMBL **34**
    snapshot.  See 01_download_databases.sh for why the two differ and why it cannot
    leak records between streams.

INPUTS
    --in   ChEMBL SQLite database, e.g. $RPR_WORK/peptides/chembl/chembl_37.db
           (the extracted chembl_37_sqlite.tar.gz of step 01 --chembl37)

OUTPUTS
    --out  chembl_peptides.json  (default $RPR_WORK/peptides/chembl_peptides.json)
           a JSON list of records with canonical SMILES, protein sequence, value in
           nM, censor qualifier, assay type, MW / heavy atoms / amide count /
           largest-ring size and the macrocycle flag.

EXPECTED RECORD COUNTS
    3,020,757 activity rows scanned -> 86,163 peptide pairs over 2,168 proteins.
    By assay type: IC50 48,144 / Ki 24,778 / EC50 7,611 / Kd 5,630.
    19,186 of the kept pairs are macrocyclic (largest ring >= 12); the macrocycle
    requirement itself is applied later, in step 17.
    ChEMBL contributes 67.4% of the final target stream.

WHERE IT RUNS / COST
    One CPU task, 4 cores, ~36 GB RAM (the SMILES -> RDKit cache dominates), ~4 min.

RUN
    python scripts/data/02_extract_chembl_peptides.py \
        --in  $RPR_WORK/peptides/chembl/chembl_37.db \
        --out $RPR_WORK/peptides/chembl_peptides.json
"""
import argparse
import os
import sqlite3, json
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT,
                help="working tree holding peptides/ proxy_data/ peptide_ft6/ "
                     "(default: $RPR_WORK)")
ap.add_argument("--in", dest="db", default=None,
                help="ChEMBL SQLite .db; default: first match of "
                     "<root>/peptides/chembl/**/chembl_*.db")
ap.add_argument("--out", dest="out", default=None,
                help="output JSON; default <root>/peptides/chembl_peptides.json")
args = ap.parse_args()

BASE = Path(args.root) / "peptides"
DB = args.db if args.db else str(next(BASE.glob("chembl/**/chembl_*.db"), ""))
OUT = Path(args.out) if args.out else BASE / "chembl_peptides.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

AA = set("ACDEFGHIKLMNPQRSTVWY")
AMIDE = Chem.MolFromSmarts("C(=O)N")
MIN_AMIDE, MIN_MW, MAX_MW, MIN_HA = 3, 500.0, 3000.0, 30
PRIORITY = {"Kd": 0, "Ki": 1, "IC50": 2, "EC50": 3}

print("DB:", DB, flush=True)
con = sqlite3.connect(DB); con.text_factory = str
cur = con.cursor()

q = """
SELECT cs.canonical_smiles, seq.sequence, act.standard_type,
       act.standard_relation, act.standard_value, td.pref_name, td.organism
FROM activities act
JOIN compound_structures cs ON cs.molregno = act.molregno
JOIN assays a            ON a.assay_id   = act.assay_id
JOIN target_dictionary td ON td.tid      = a.tid
JOIN target_components tc ON tc.tid      = td.tid
JOIN component_sequences seq ON seq.component_id = tc.component_id
WHERE act.standard_type IN ('Ki','Kd','IC50','EC50')
  AND act.standard_units = 'nM'
  AND act.standard_value IS NOT NULL
  AND td.target_type = 'SINGLE PROTEIN'
"""
cur.execute(q)

best = {}   # (smiles, seq) -> record (keep best assay-priority)
molcache = {}
n = 0
while True:
    rows = cur.fetchmany(50000)
    if not rows: break
    for smi, seq, typ, rel, val, pref, org in rows:
        n += 1
        if not smi or not seq: continue
        seq = seq.strip().upper()
        if not (20 <= len(seq) <= 2000) or not set(seq) <= AA: continue
        try: val = float(val)
        except: continue
        if not (1e-3 <= val <= 1e6): continue
        # cheap peptide prefilter before RDKit
        if (smi.count("C(=O)N")+smi.count("NC(=O)")+smi.count("C(N)=O")) < MIN_AMIDE: continue
        if len(smi) < 60: continue
        # RDKit peptide check (cache per smiles)
        if smi not in molcache:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                molcache[smi] = None
            else:
                na = len(m.GetSubstructMatches(AMIDE))
                mw = Descriptors.MolWt(m); ha = m.GetNumHeavyAtoms()
                rings = m.GetRingInfo().AtomRings()
                mr = max((len(r) for r in rings), default=0)
                ok = (na >= MIN_AMIDE and MIN_MW <= mw <= MAX_MW and ha >= MIN_HA)
                molcache[smi] = (Chem.MolToSmiles(m), na, round(mw,2), ha, mr) if ok else None
        info = molcache[smi]
        if info is None: continue
        csmi, na, mw, ha, mr = info
        q3 = "=" if rel in (None, "=", "") else (">" if ">" in str(rel) else ("<" if "<" in str(rel) else "="))
        key = (csmi, seq)
        rec = {
            "smiles": csmi, "protein_seq": seq, "exp_value_nM": val,
            "qualifier": q3, "exp_type": typ, "ligand_mw": mw, "n_heavy": ha,
            "n_amide": na, "max_ring": mr, "macrocycle": mr >= 12,
            "uniprot": "", "pmid": "", "pdb": "",
            "target_name": pref or "", "organism": org or "",
        }
        if key not in best or PRIORITY.get(typ, 9) < PRIORITY.get(best[key]["exp_type"], 9):
            best[key] = rec
    if n % 500000 == 0:
        print(f"  scanned {n} activity rows, kept {len(best)}", flush=True)

con.close()
kept = list(best.values())
json.dump(kept, open(OUT, "w"))
from collections import Counter
print("="*60)
print(f"ChEMBL peptide pairs kept: {len(kept)}  (scanned {n} activity rows)")
print(f"unique proteins: {len(set(k['protein_seq'] for k in kept))}")
print(f"by assay: {Counter(k['exp_type'] for k in kept)}")
print(f"macrocycles: {sum(k['macrocycle'] for k in kept)}")
print("saved ->", OUT)
