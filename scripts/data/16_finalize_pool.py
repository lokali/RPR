"""Step 16 -- apply the two size bounds to the molecule Boltz actually sees.

WHAT THIS STEP DOES
    The pool was filtered on the deposited SMILES, but boltz.data.parse.schema.standardize()
    strips counterions and co-crystallised fragments before featurisation, so both
    bounds -- Boltz-2's > 50 heavy-atom lower bound and the affinity module's
    256-token cap -- are re-applied here to the *standardized* molecule, i.e. to what
    the model actually sees.  Writes the final manifest plus a per-pair audit trail
    (n_heavy_std and smiles_std are added to every surviving record).

    Three ways a record leaves here, matching appendix steps 5-6:
      metal_or_boron        standardize() raises: the ChEMBL pipeline removes molecules
                            containing a metal or more than seven borons outright.
                            Largely 177Lu / 188Re / 68Ga-chelated radiopharmaceutical
                            peptides.
      below_50_after_std    the deposited molecule cleared 50 heavy atoms only because
                            of its counterions.
      above_256_token_cap   beyond the affinity module's token-cropping capacity.

INPUTS
    --in  manifest_v6_final.json from step 15 (the featurised pool)
    Boltz source tree, for boltz.data.parse.schema.standardize -- the *same* function
    the featuriser calls, so "standardized" means one thing across the pipeline.

OUTPUTS
    --out manifest_v6_FINAL.json (default <root>/peptide_ft6/manifest_v6_FINAL.json)

EXPECTED RECORD COUNTS
    60,964 pairs in (appendix steps 1-4, over 2,769 proteins)
      - 87 metal_or_boron
      - 373 below_50_after_std
      - 155 above_256_token_cap      (largest reaching 423 heavy atoms)
      = 60,349 pairs out.
    Heavy atoms after standardisation span 51-213 with a median of 80; 27.2% of the
    final target pairs fall in 51-70, 33.0% in 70-90, 39.9% above 90, and 34.4% inside
    the 85-135 window clinical oral macrocycles occupy.

WHERE IT RUNS / COST
    One CPU task, ~30 min, < 8 GB RAM.

RUN
    PYTHONPATH=$RPR_RELEASE/boltz2_rpr/src \
    python scripts/data/16_finalize_pool.py \
        --in  $RPR_WORK/peptide_ft6/manifest_v6_final.json \
        --out $RPR_WORK/peptide_ft6/manifest_v6_FINAL.json
"""
import argparse
import os
import sys, json, collections, statistics as st
from pathlib import Path

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")
# The Boltz fork that carries the method; the released tree ships it as boltz2_rpr/.
DEFAULT_BOLTZ_SRC = os.environ.get(
    "BOLTZ_SRC", str(Path(__file__).resolve().parents[2] / "boltz2_rpr" / "src"))

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--in", dest="inp", default=None,
                help="step-15 manifest; default <root>/peptide_ft6/manifest_v6_final.json")
ap.add_argument("--out", dest="out", default=None,
                help="output manifest; default <root>/peptide_ft6/manifest_v6_FINAL.json")
ap.add_argument("--boltz-src", default=DEFAULT_BOLTZ_SRC,
                help="Boltz source tree providing boltz.data.parse.schema "
                     "(default: $BOLTZ_SRC, else <release>/boltz2_rpr/src)")
args = ap.parse_args()

sys.path.insert(0, args.boltz_src)
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
from boltz.data.parse.schema import standardize

P6 = Path(args.root) / "peptide_ft6"
INP = Path(args.inp) if args.inp else P6 / "manifest_v6_final.json"
OUT = Path(args.out) if args.out else P6 / "manifest_v6_FINAL.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

man = json.load(open(INP))

final, drop = {}, collections.Counter()
for n, v in man.items():
    try:
        out = standardize(v["smiles"])
    except Exception:
        drop["metal_or_boron"] += 1; continue
    hv = Chem.MolFromSmiles(out).GetNumHeavyAtoms()
    if hv <= 50:
        drop["below_50_after_std"] += 1; continue
    if hv > 256:
        drop["above_256_token_cap"] += 1; continue
    w = dict(v); w["n_heavy_std"] = hv; w["smiles_std"] = out
    final[n] = w
print("removed:")
for k, c in drop.most_common():
    print(f"  {k:24s} {c}")
print(f"final pair count: {len(final)}")
json.dump(final, open(OUT, "w"))

prots = {v["protein_seq"] for v in final.values()}
ligs = {v["smiles_std"] for v in final.values()}
print(f"unique proteins: {len(prots)}   unique ligands (after standardisation): {len(ligs)}")
pc = collections.Counter(v["protein_seq"] for v in final.values())
c = sorted(pc.values(), reverse=True)
print(f"per protein: median {st.median(c)} mean {st.mean(c):.1f} max {c[0]}; "
      f"top-50 hold {100*sum(c[:50])/len(final):.1f}%; singleton proteins {sum(1 for x in c if x==1)}")
hv = [v["n_heavy_std"] for v in final.values()]
print(f"heavy atoms (after standardisation): median {st.median(hv)} range {min(hv)}-{max(hv)}")
for a, b in [(51,70),(70,90),(90,110),(110,135),(135,257)]:
    k = sum(1 for x in hv if a <= x < b)
    print(f"  {a:3d}-{b:3d}: {k:6d} {100*k/len(hv):5.1f}%")
print(f"  85-135 clinical window: {100*sum(1 for x in hv if 85<=x<=135)/len(hv):.1f}%")
