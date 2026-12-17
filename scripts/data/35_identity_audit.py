"""Step 35 -- one chemical identity for both streams, plus cross-domain and external audits.

WHAT THIS STEP DOES
    The target manifest carries smiles_std from step 16; the source manifest carries
    only the deposited SMILES.  Comparing those two directly would call the same molecule
    different names, so both are recomputed here through the same function the featuriser
    uses (boltz.data.parse.schema.standardize), making "same key" mean "same model input".
    Failures are recorded, never merged under a null key -- a null key would silently
    join every unparseable ligand into one block in step 36.

    The same key is computed for both PepBenchmark regression subsets, so the 26 target
    pairs that share a ligand with an external benchmark can be excluded in step 36
    rather than discovered after the fact.

INPUTS
    --target    manifest_target_v7.json (step 17)
    --source    manifest_source_v7.json (step 19)
    --pepbench  <root>/pepbench, holding PpI_ba/pep_smiles.csv and
                nc-PpI_ba/pep_smiles.csv (step 90's inputs)

OUTPUTS
    ligand_key_v7.json    {"target": {record: key}, "source": {record: key}}
    exclusions_v7.json    identity failures, cross-domain shared keys, pepbench overlap
    ident_fail_v7.json    the exception text per SMILES that could not be standardized

EXPECTED RECORD COUNTS
    19,985 target records and 19,996 source records in; 10,442 unique target SMILES and
    ~13,700 unique source SMILES standardized.  The pepbench overlap found here is what
    becomes the 26 target pairs step 36 excludes, taking the target stream from 19,985
    to the 19,959 of Table 2.

WHERE IT RUNS / COST
    One CPU task, ~1 h (standardisation of ~24k unique ligands), < 8 GB RAM.

RUN
    PYTHONPATH=$RPR_RELEASE/boltz2_rpr/src \
    python scripts/data/35_identity_audit.py --root $RPR_WORK
"""
import argparse
import json, sys, csv, os
from pathlib import Path

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")
DEFAULT_BOLTZ_SRC = os.environ.get(
    "BOLTZ_SRC", str(Path(__file__).resolve().parents[2] / "boltz2_rpr" / "src"))

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--target", default=None,
                help="default <root>/peptide_ft6/manifest_target_v7.json")
ap.add_argument("--source", default=None,
                help="default <root>/peptide_ft6/manifest_source_v7.json")
ap.add_argument("--pepbench", default=None, help="default <root>/pepbench")
ap.add_argument("--out", dest="out", default=None,
                help="output directory; default <root>/peptide_ft6")
ap.add_argument("--boltz-src", default=DEFAULT_BOLTZ_SRC,
                help="Boltz source tree (default: $BOLTZ_SRC, else <release>/boltz2_rpr/src)")
args = ap.parse_args()

sys.path.insert(0, args.boltz_src)
from boltz.data.parse.schema import standardize

B = Path(args.root)
P6 = str(Path(args.out) if args.out else B / "peptide_ft6")
PB = str(Path(args.pepbench) if args.pepbench else B / "pepbench")
TGT_IN = args.target or f"{B}/peptide_ft6/manifest_target_v7.json"
SRC_IN = args.source or f"{B}/peptide_ft6/manifest_source_v7.json"
os.makedirs(P6, exist_ok=True)

def keys_for(smiles_list):
    out, fail = {}, {}
    for s in smiles_list:
        try:
            k = standardize(s)
            if not k: raise ValueError("empty")
            out[s] = k
        except Exception as e:
            fail[s] = f"{type(e).__name__}: {e}"
    return out, fail

tgt = json.load(open(TGT_IN))
src = json.load(open(SRC_IN))
print(f"target {len(tgt)} records, source {len(src)} records", flush=True)

t_raw = sorted({v["smiles"] for v in tgt.values()})
s_raw = sorted({v["smiles"] for v in src.values()})
print(f"unique deposited SMILES: target {len(t_raw)}, source {len(s_raw)}  -> standardizing", flush=True)
tk, tf = keys_for(t_raw); print(f"  target done, {len(tf)} failures", flush=True)
sk, sf = keys_for(s_raw); print(f"  source done, {len(sf)} failures", flush=True)

pb = {}
for sub in ("PpI_ba", "nc-PpI_ba"):
    p = f"{PB}/{sub}/pep_smiles.csv"
    if not os.path.exists(p): continue
    with open(p) as fh:
        for row in csv.DictReader(fh):
            s = row.get("feature") or next(iter(row.values()))
            if s: pb.setdefault(sub, []).append(s)
pbk = {}
for sub, lst in pb.items():
    k, f = keys_for(sorted(set(lst)))
    pbk[sub] = set(k.values())
    print(f"  pepbench/{sub}: {len(set(lst))} unique ligands, "
          f"{len(f)} standardisation failures", flush=True)

TK = {n: tk.get(v["smiles"]) for n, v in tgt.items()}
SK = {n: sk.get(v["smiles"]) for n, v in src.items()}
excl = {"target_ident_fail": [n for n, k in TK.items() if not k],
        "source_ident_fail": [n for n, k in SK.items() if not k]}
tset = {k for k in TK.values() if k}; sset = {k for k in SK.values() if k}

print("\n=== audit ===")
print(f"identity unavailable: target {len(excl['target_ident_fail'])} records, "
      f"source {len(excl['source_ident_fail'])} records")
cross = tset & sset
print(f"ligand identities shared across domains: {len(cross)}")
n_t = sum(1 for n in TK if TK[n] in cross); n_s = sum(1 for n in SK if SK[n] in cross)
print(f"  affecting target {n_t} records / source {n_s} records")
for sub, ks in pbk.items():
    print(f"pepbench/{sub} shares {len(ks & tset)} ligand identities with target, "
          f"{len(ks & sset)} with source")
excl["cross_domain_shared_ligand_keys"] = sorted(cross)
excl["pepbench_overlap"] = {sub: {"with_target": sorted(ks & tset),
                                  "with_source": sorted(ks & sset)} for sub, ks in pbk.items()}
json.dump({"target": TK, "source": SK}, open(f"{P6}/ligand_key_v7.json", "w"))
json.dump(excl, open(f"{P6}/exclusions_v7.json", "w"), indent=1)
json.dump({"target_std_fail": tf, "source_std_fail": sf}, open(f"{P6}/ident_fail_v7.json", "w"), indent=1)
print("\nwrote ligand_key_v7.json / exclusions_v7.json / ident_fail_v7.json")
