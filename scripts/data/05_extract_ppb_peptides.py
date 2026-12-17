"""Step 05 -- PPB-Affinity -> peptide-protein affinity pairs (with real PDB structures).

WHAT THIS STEP DOES
    For each PPB-Affinity row: fetches the RCSB FASTA for its PDB entry, maps the
    deposited ligand chain to a sequence, and keeps rows whose ligand chain is of
    peptide length (4-50 residues) and whose receptor chain is a 20-2000 residue
    protein.  The peptide chain is converted to a *linear* peptide SMILES with
    Chem.MolFromSequence so that the Boltz affinity head sees a small-molecule-style
    ligand; the receptor chain becomes the target protein sequence.

    The FASTA fetch must run on a login node -- compute nodes in this cluster have no
    outbound network -- and the downloaded files are cached under <fasta-dir>, so a
    re-run is offline.

    PPB-Affinity passes these filters but, as the appendix records, *none* of its
    entries survive the macrocycle requirement of step 17: the approximated ligands
    are linear peptides by construction, so PPB contributes 0% of the final target
    stream.  It is kept in the pipeline because dropping it would mean choosing
    databases by what they contribute.

INPUTS
    --in        PPB-Affinity.xlsx (3,032 unique PDB entries; see step 01)
    --fasta-dir cache directory for the per-entry RCSB FASTA files
                (default <root>/peptides/ppb_affinity/fasta)

OUTPUTS
    --out       ppb_peptides.json (default $RPR_WORK/peptides/ppb_peptides.json)

EXPECTED RECORD COUNTS
    487 pairs over 391 unique receptors, from 3,032 PDB entries.
    By source data set: PDBbind v2020 431 / SKEMPI v2.0 36 / ATLAS 18 /
    Affinity Benchmark v5.5 2.  0 survive step 17.

WHERE IT RUNS / COST
    Login node (network).  ~25 min, dominated by 3,032 sequential RCSB requests.

RUN
    python scripts/data/05_extract_ppb_peptides.py \
        --in  $PPB_XLSX \
        --out $RPR_WORK/peptides/ppb_peptides.json
"""
import argparse
import os
import pandas as pd, json, re, time, urllib.request
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--in", dest="xlsx", default=None,
                help="PPB-Affinity.xlsx (default: $PPB_XLSX, else "
                     "<root>/peptides/ppb_affinity/PPB-Affinity.xlsx)")
ap.add_argument("--fasta-dir", dest="fadir", default=None,
                help="RCSB FASTA cache (default <root>/peptides/ppb_affinity/fasta)")
ap.add_argument("--out", dest="out", default=None,
                help="output JSON; default <root>/peptides/ppb_peptides.json")
args = ap.parse_args()

BASE = Path(args.root) / "peptides"
XLSX = Path(args.xlsx or os.environ.get("PPB_XLSX") or BASE / "ppb_affinity/PPB-Affinity.xlsx")
FADIR = Path(args.fadir) if args.fadir else BASE / "ppb_affinity/fasta"
FADIR.mkdir(parents=True, exist_ok=True)
OUT = Path(args.out) if args.out else BASE / "ppb_peptides.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

AA = set("ACDEFGHIKLMNPQRSTVWY")
PEP_MIN, PEP_MAX = 4, 50          # peptide ligand length (residues)
REC_MIN, REC_MAX = 20, 2000       # receptor protein length

def fetch_fasta(pdb):
    fp = FADIR/f"{pdb}.fasta"
    if fp.exists() and fp.stat().st_size > 0:
        return fp.read_text()
    url = f"https://www.rcsb.org/fasta/entry/{pdb}"
    for _ in range(3):
        try:
            txt = urllib.request.urlopen(url, timeout=30).read().decode()
            fp.write_text(txt); return txt
        except Exception:
            time.sleep(1)
    return ""

def parse_fasta_chains(txt):
    """map auth chain id -> sequence, from RCSB fasta headers.
    header: >PDB_ENTITY|Chains A, B|name|org"""
    chains = {}
    cur_ids, cur_seq = [], []
    for line in txt.splitlines():
        if line.startswith(">"):
            if cur_ids and cur_seq:
                s = "".join(cur_seq)
                for c in cur_ids: chains[c] = s
            cur_seq = []
            m = re.search(r"\|Chains?\s+([^|]+)\|", line)
            cur_ids = []
            if m:
                for tok in m.group(1).split(","):
                    tok = tok.strip()
                    # forms: "A" or "A[auth B]"
                    ma = re.search(r"\[auth\s+([A-Za-z0-9]+)\]", tok)
                    cur_ids.append(ma.group(1) if ma else tok.split()[0])
        else:
            cur_seq.append(line.strip())
    if cur_ids and cur_seq:
        s = "".join(cur_seq)
        for c in cur_ids: chains[c] = s
    return chains

def main():
    df = pd.read_excel(XLSX)
    pdbs = sorted(df["PDB"].dropna().unique())
    print(f"{len(df)} rows, {len(pdbs)} unique PDBs. fetching FASTA...", flush=True)
    cache = {}
    for i, p in enumerate(pdbs):
        cache[p] = parse_fasta_chains(fetch_fasta(str(p)))
        if (i+1) % 200 == 0: print(f"  fetched {i+1}/{len(pdbs)}", flush=True)

    kept, seen = [], set()
    for _, r in df.iterrows():
        pdb = str(r["PDB"]); kd = r["KD(M)"]
        if pdb not in cache or not isinstance(kd, (int, float)) or not (kd > 0): continue
        chains = cache[pdb]
        lig_ids = [c.strip() for c in str(r["Ligand Chains"]).replace(";", ",").split(",") if c.strip()]
        rec_ids = [c.strip() for c in str(r["Receptor Chains"]).replace(";", ",").split(",") if c.strip()]
        # pick a peptide-length ligand chain
        pep_seq = None
        for c in lig_ids:
            s = chains.get(c, "")
            if s and PEP_MIN <= len(s) <= PEP_MAX and set(s) <= AA:
                pep_seq = s; break
        if pep_seq is None: continue
        # receptor sequence (first valid receptor chain)
        rec_seq = None
        for c in rec_ids:
            s = chains.get(c, "")
            if s and REC_MIN <= len(s) <= REC_MAX and set(s) <= AA:
                rec_seq = s; break
        if rec_seq is None: continue
        m = Chem.MolFromSequence(pep_seq)   # linear peptide SMILES
        if m is None: continue
        smi = Chem.MolToSmiles(m)
        mw = Descriptors.MolWt(m); ha = m.GetNumHeavyAtoms()
        key = (smi, rec_seq)
        if key in seen: continue
        seen.add(key)
        kept.append({
            "smiles": smi, "protein_seq": rec_seq, "peptide_seq": pep_seq,
            "exp_value_nM": float(kd)*1e9, "qualifier": "=", "exp_type": "Kd",
            "ligand_mw": round(mw, 2), "n_heavy": ha, "pep_len": len(pep_seq),
            "affinity_method": str(r.get("Affinity Method", "")),
            "uniprot": "", "pmid": str(r.get("Affinity PubMed ID", "")),
            "pdb": pdb, "source": str(r.get("Source Data Set", "")),
            "subgroup": str(r.get("Subgroup", "")), "has_structure": True,
            "linear_smiles_approx": True,
        })
    json.dump(kept, open(OUT, "w"))
    from collections import Counter
    print("="*60)
    print(f"PPB peptide pairs kept: {len(kept)}")
    print(f"unique receptors: {len(set(k['protein_seq'] for k in kept))}")
    print(f"pep_len dist: {Counter(min(k['pep_len']//5*5,50) for k in kept)}")
    print(f"by source: {Counter(k['source'] for k in kept)}")
    print("saved ->", OUT)

if __name__ == "__main__":
    main()
