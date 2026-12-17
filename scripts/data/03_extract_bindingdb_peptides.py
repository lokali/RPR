"""Step 03 -- exhaustive BindingDB scan for peptide / macrocycle ligands with affinity.

WHAT THIS STEP DOES
    Streams BindingDB_All.tsv and keeps every peptide-like ligand measured against a
    single protein sequence.  No candidate cap on the file as a whole; a per-target cap
    of 60 pairs keeps one heavily assayed target from dominating the pool.  Records the
    assay type, the censor qualifier (kept, not discarded -- 18.5% of the final target
    stream carries one) and ring/macrocycle information.  Peptide-likeness is the same
    operational definition as step 02: >= 3 amide bonds, 500 <= MW <= 3000, >= 30 heavy
    atoms.  On a value conflict within one row the priority is Kd > Ki > IC50 > EC50,
    thermodynamic before functional.

INPUTS
    --in   BindingDB_All.tsv (snapshot 2025-03-31, 6,453,311,375 bytes,
           3,005,378 data rows; see 01_download_databases.sh)

OUTPUTS
    --out  bindingdb_peptides_full.json
           (default $RPR_WORK/peptides/bindingdb_peptides_full.json)

EXPECTED RECORD COUNTS
    3,005,378 rows scanned -> 38,062 pairs over 2,405 proteins.
    By assay type: IC50 22,771 / Ki 9,592 / EC50 3,574 / Kd 2,125.
    By qualifier: "=" 31,651 / ">" 5,092 / "<" 1,319.
    7,597 (20.0%) are macrocyclic; MW 500.0-2999.36, median 762.92.
    BindingDB contributes 31.6% of the final target stream.

WHERE IT RUNS / COST
    One CPU task, 4 cores, ~7 GB RAM, ~2.5 min.

RUN
    python scripts/data/03_extract_bindingdb_peptides.py \
        --in  $BINDINGDB_TSV \
        --out $RPR_WORK/peptides/bindingdb_peptides_full.json
"""
import argparse
import os
import csv, sys, json, re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
csv.field_size_limit(sys.maxsize)

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")
DEFAULT_TSV = os.environ.get(
    "BINDINGDB_TSV",
    "./rpr_work/raw/bindingdb/BindingDB_All.tsv")

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--in", dest="tsv", default=DEFAULT_TSV,
                help="BindingDB_All.tsv (default: $BINDINGDB_TSV)")
ap.add_argument("--out", dest="out", default=None,
                help="output JSON; default <root>/peptides/bindingdb_peptides_full.json")
args = ap.parse_args()

TSV = Path(args.tsv)
OUTFILE = Path(args.out) if args.out else Path(args.root) / "peptides" / "bindingdb_peptides_full.json"
OUT = OUTFILE.parent; OUT.mkdir(parents=True, exist_ok=True)

# column indices (0-based)
C_SMI, C_KI, C_IC50, C_KD, C_EC50 = 1, 8, 9, 10, 11
C_PMID, C_PDB, C_SEQ, C_UNIP = 19, 28, 38, 42
C_TNAME, C_ORG = 6, 7

AA = set("ACDEFGHIKLMNPQRSTVWY")
AMIDE = Chem.MolFromSmarts("C(=O)N")

# inclusive peptide/macrocycle filter (maximize recall, stay peptidic)
MIN_AMIDE = 3
MIN_MW    = 500.0
MAX_MW    = 3000.0
MIN_HA    = 30
PER_SEQ_CAP = 60     # avoid one target dominating

def parse_val(s):
    """return (value_nM, qualifier) or (None,None). qualifier in {'=','>','<'}."""
    if not s: return None, None
    s = s.strip()
    if not s: return None, None
    q = "="
    m = re.match(r"^\s*([<>]=?)\s*", s)
    if m:
        q = "<" if m.group(1).startswith("<") else ">"
        s = s[m.end():]
    # ranges like "1-10": take midpoint
    s = s.replace(" ", "")
    try:
        if "-" in s and not s.startswith("-"):
            a, b = s.split("-", 1); v = (float(a)+float(b))/2
        else:
            v = float(s)
    except Exception:
        return None, None
    if v <= 0: return None, None
    return v, q

def pick_value(row):
    """priority Kd -> Ki -> IC50 -> EC50."""
    for col, typ in ((C_KD,"Kd"), (C_KI,"Ki"), (C_IC50,"IC50"), (C_EC50,"EC50")):
        v, q = parse_val(row[col] if col < len(row) else "")
        if v is not None and 1e-3 <= v <= 1e6:
            return v, q, typ
    return None, None, None

cands, seen, per_seq = [], set(), {}
n_rows = n_pass_pre = 0
with open(TSV, newline="") as f:
    rd = csv.reader(f, delimiter="\t")
    next(rd)  # header
    for row in rd:
        n_rows += 1
        if len(row) <= C_SEQ: continue
        smi = row[C_SMI].strip(); seq = row[C_SEQ].strip().upper().replace(" ", "")
        if not smi or not seq: continue
        # cheap prefilter before RDKit: crude amide substring count + long-ish SMILES
        if (smi.count("C(=O)N") + smi.count("NC(=O)") + smi.count("C(N)=O")) < MIN_AMIDE: continue
        if len(smi) < 60: continue
        if not (20 <= len(seq) <= 2000): continue
        if not set(seq) <= AA: continue
        val, qual, typ = pick_value(row)
        if val is None: continue
        n_pass_pre += 1
        m = Chem.MolFromSmiles(smi)
        if m is None: continue
        n_amide = len(m.GetSubstructMatches(AMIDE))
        if n_amide < MIN_AMIDE: continue
        mw = Descriptors.MolWt(m); ha = m.GetNumHeavyAtoms()
        if not (MIN_MW <= mw <= MAX_MW and ha >= MIN_HA): continue
        rings = m.GetRingInfo().AtomRings()
        max_ring = max((len(r) for r in rings), default=0)
        macro = max_ring >= 12
        csmi = Chem.MolToSmiles(m)
        key = (csmi, seq)
        if key in seen: continue
        if per_seq.get(seq, 0) >= PER_SEQ_CAP: continue
        seen.add(key); per_seq[seq] = per_seq.get(seq, 0) + 1
        cands.append({
            "smiles": csmi, "protein_seq": seq,
            "exp_value_nM": val, "qualifier": qual, "exp_type": typ,
            "ligand_mw": round(mw, 2), "n_heavy": ha, "n_amide": n_amide,
            "max_ring": max_ring, "macrocycle": macro,
            "uniprot": row[C_UNIP].strip() if C_UNIP < len(row) else "",
            "pmid": row[C_PMID].strip() if C_PMID < len(row) else "",
            "pdb": row[C_PDB].strip() if C_PDB < len(row) else "",
            "target_name": row[C_TNAME].strip() if C_TNAME < len(row) else "",
            "organism": row[C_ORG].strip() if C_ORG < len(row) else "",
        })
        if n_rows % 200000 == 0:
            print(f"...scanned {n_rows} rows, prefilter-pass {n_pass_pre}, kept {len(cands)}", flush=True)

json.dump(cands, open(OUTFILE, "w"))

# summary
from collections import Counter
by_type = Counter(c["exp_type"] for c in cands)
by_qual = Counter(c["qualifier"] for c in cands)
n_macro = sum(c["macrocycle"] for c in cands)
n_prot = len(set(c["protein_seq"] for c in cands))
mws = sorted(c["ligand_mw"] for c in cands)
print("="*60)
print(f"TOTAL kept: {len(cands)}   unique proteins: {n_prot}")
print(f"by assay type: {dict(by_type)}")
print(f"by qualifier : {dict(by_qual)}")
print(f"macrocycles (ring>=12): {n_macro}  ({100*n_macro/max(len(cands),1):.1f}%)")
if mws:
    print(f"MW range: {mws[0]}-{mws[-1]}  median {mws[len(mws)//2]}")
print(f"rows scanned: {n_rows}")
print("saved ->", OUTFILE)
