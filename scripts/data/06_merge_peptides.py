"""Step 06 -- merge the four peptide affinity sources into one unified pool.

WHAT THIS STEP DOES
    Deduplicates by (canonical SMILES, protein sequence) across PPB-Affinity, PDBBind,
    BindingDB and ChEMBL -- appendix step 3.  Source priority on a collision prefers
    the databases that carry an experimental structure (PPB 0 < PDBBind 1 <
    BindingDB 2 < ChEMBL 3), and within one source rank the assay type with the higher
    thermodynamic priority wins (Kd/pAff 0 < Ki 1 < IC50 2 < EC50 3).  That is exactly
    appendix step 2: "assay types are preferred Kd > Ki > IC50 > EC50 (thermodynamic
    before functional) and records carrying an experimental structure win ties".

    Labels are converted to Boltz-2's convention, log10 of a micromolar value:
    label_log_uM = log10(value_nM) - 3.

    Ligands close to the three case-study drugs (Morgan r=2/2048 Tanimoto >= 0.7) are
    *tagged* (`target_analog`) but KEPT -- leakage is handled by the split, not by
    deleting records.  If none of the drug YAMLs is present the tag is simply never
    set; nothing else changes.

INPUTS
    <root>/peptides/ppb_peptides.json             (step 05, 487)
    <root>/peptides/pdbbind_peptides.json         (step 04, 1,702)
    <root>/peptides/bindingdb_peptides_full.json  (step 03, 38,062)
    <root>/peptides/chembl_peptides.json          (step 02, 86,163)
    --drug-yaml  (repeatable) Boltz input YAMLs of the case-study drugs, used only
                 for the `target_analog` tag

OUTPUTS
    --out  unified_peptides.json (default <root>/peptides/unified_peptides.json)

EXPECTED RECORD COUNTS
    126,414 raw -> 104,686 pairs after dedup, over 3,722 proteins.
    After dedup by source: ChEMBL 64,453 / BindingDB 38,044 / PDBBind 1,702 / PPB 487.
    23,316 are macrocyclic (largest ring >= 12).
    This pool is the input to the featuriser; steps 1-4 of the appendix then yield the
    60,964 pairs over 2,769 proteins quoted there (that figure counts the pool after
    the featuriser has also dropped what it cannot build -- see step 15/16).

WHERE IT RUNS / COST
    One CPU task, ~10 min, ~16 GB RAM (fingerprinting every unique ligand).

RUN
    python scripts/data/06_merge_peptides.py \
        --root $RPR_WORK \
        --out  $RPR_WORK/peptides/unified_peptides.json
"""
import argparse
import os
import json, math, yaml
from pathlib import Path
from collections import Counter
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")
# The case-study docking inputs live beside the working tree, not inside it.
DEFAULT_DRUG_YAMLS = [
    "Icotrokinra_docking/src/boltz/inputs/icotrokinra_affinity.yaml",
    "MK0616_PCSK9_docking/src/boltz/inputs/mk0616_affinity.yaml",
    "LUNA18_KRAS_docking/src/boltz/inputs/luna18_affinity.yaml",
]

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--in", dest="indir", default=None,
                help="directory holding the four per-source JSONs "
                     "(default <root>/peptides)")
ap.add_argument("--out", dest="out", default=None,
                help="output JSON; default <root>/peptides/unified_peptides.json")
ap.add_argument("--drug-yaml", dest="drug_yamls", action="append", default=None,
                help="case-study drug YAML for the target_analog tag; repeatable. "
                     "Default: $RPR_CASE_STUDIES/<the three docking inputs>")
ap.add_argument("--analog-threshold", type=float, default=0.7,
                help="Tanimoto cutoff for the target_analog tag (default 0.7)")
args = ap.parse_args()

BASE = Path(args.indir) if args.indir else Path(args.root) / "peptides"
OUTFILE = Path(args.out) if args.out else BASE / "unified_peptides.json"
OUTFILE.parent.mkdir(parents=True, exist_ok=True)

if args.drug_yamls:
    DRUG_YAMLS = {Path(p).stem: Path(p) for p in args.drug_yamls}
else:
    case_root = Path(os.environ.get(
        "RPR_CASE_STUDIES", "./rpr_work"))
    DRUG_YAMLS = {Path(rel).stem: case_root / rel for rel in DEFAULT_DRUG_YAMLS}

# source files with priority rank (lower = preferred on dedup); has_structure
SOURCES = [
    ("ppb_peptides.json",            "PPB",       0, True),
    ("pdbbind_peptides.json",        "PDBBind",   1, True),
    ("bindingdb_peptides_full.json", "BindingDB", 2, False),
    ("chembl_peptides.json",         "ChEMBL",    3, False),
]
ASSAY_PRI = {"Kd": 0, "Ki": 1, "IC50": 2, "EC50": 3, "pAff(PDBBind)": 0}

def drug_fps():
    fps = {}
    for name, f in DRUG_YAMLS.items():
        if not Path(f).exists():
            print("MISSING drug yaml", f)
            continue
        d = yaml.safe_load(open(f))
        for s in d.get("sequences", []):
            if "ligand" in s and "smiles" in s["ligand"]:
                m = Chem.MolFromSmiles(s["ligand"]["smiles"])
                if m: fps[name] = AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)
    return fps
DFPS = drug_fps()
print("drug FPs:", list(DFPS.keys()))

def is_target_like(smi, thr=args.analog_threshold):
    m = Chem.MolFromSmiles(smi)
    if m is None: return False
    fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)
    return any(DataStructs.TanimotoSimilarity(fp, d) >= thr for d in DFPS.values())

merged = {}
per_source_raw = Counter()
for fn, sname, rank, has_struct in SOURCES:
    p = BASE/fn
    if not p.exists():
        print("MISSING", fn); continue
    recs = json.load(open(p))
    per_source_raw[sname] = len(recs)
    for r in recs:
        key = (r["smiles"], r["protein_seq"])
        r = dict(r)
        r["source"] = sname
        r["has_structure"] = r.get("has_structure", has_struct)
        cur = merged.get(key)
        if cur is None:
            merged[key] = r
        else:
            # prefer lower source rank, then better assay
            cur_rank = next(x[2] for x in SOURCES if x[1] == cur["source"])
            if rank < cur_rank or (rank == cur_rank and
               ASSAY_PRI.get(r.get("exp_type"), 9) < ASSAY_PRI.get(cur.get("exp_type"), 9)):
                merged[key] = r

print("after dedup:", len(merged), "(raw total", sum(per_source_raw.values()), ")")

# tag target-drug analogs (KEEP them; leakage is handled by protein-disjoint split)
final, n_tag = [], 0
for r in merged.values():
    r["target_analog"] = bool(is_target_like(r["smiles"]))
    if r["target_analog"]: n_tag += 1
    v = r["exp_value_nM"]
    r["label_log_uM"] = round(math.log10(v) - 3.0, 4)  # log10(nM)-3 = log10(uM)
    final.append(r)

json.dump(final, open(OUTFILE, "w"))

# summary
by_src = Counter(r["source"] for r in final)
by_assay = Counter(r["exp_type"] for r in final)
by_qual = Counter(r.get("qualifier", "=") for r in final)
n_macro = sum(bool(r.get("macrocycle")) for r in final)
n_struct = sum(bool(r.get("has_structure")) for r in final)
n_prot = len(set(r["protein_seq"] for r in final))
print("="*60)
print(f"UNIFIED peptide pool: {len(final)} pairs   ({n_tag} tagged target_analog, KEPT)")
print(f"unique proteins: {n_prot}")
print(f"by source (after dedup): {dict(by_src)}")
print(f"raw per source          : {dict(per_source_raw)}")
print(f"by assay: {dict(by_assay)}")
print(f"by qualifier: {dict(by_qual)}")
print(f"macrocycles (ring>=12): {n_macro}  ({100*n_macro/len(final):.1f}%)")
print(f"with real structure: {n_struct}")
print("saved ->", OUTFILE)
