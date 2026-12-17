"""Step 11 -- export a normalized ChEMBL 34 small-molecule affinity proxy (record level).

WHAT THIS STEP DOES
    Reproduces Boltz-2's own affinity curation at the record level, from the archived
    ChEMBL **34** snapshot (not the ChEMBL 37 release the peptide stream of steps 02-06
    uses; see 01_download_databases.sh).  The SQL enforces, directly from the appendix:
    single-protein targets only (target_type = 'SINGLE PROTEIN' and exactly one
    target component), biochemical or functional assays only (assay_type in B, F),
    confidence_score = 9 so nothing low-confidence or unreliable is admitted, nM units,
    no data_validity_comment, no potential duplicates.  Each molecule then goes through
    the ChEMBL structure-curation pipeline (standardize_mol + get_parent_mol, which
    strips counterions and co-crystallised fragments and keeps the largest component),
    is rejected above 50 heavy atoms -- Boltz-2's bound -- and is screened against the
    RDKit PAINS catalog.  Values are stored both in nM and as log10(uM).

    This is the cheap, record-level stage.  Assay-level activity-range and chemical
    similarity filters are intentionally applied later (step 12), before any MSA
    generation, because they are what costs money to get wrong.

INPUTS
    db      ChEMBL 34 SQLite database, e.g.
            $RPR_WORK/proxy_data/raw/chembl_34/chembl_34/chembl_34_sqlite/chembl_34.db
            (25,373,446,144 bytes; release row "ChEMBL_34; creation date 2024-03-28")

OUTPUTS
    output  gzipped JSONL, one normalized record per line, e.g.
            $RPR_WORK/proxy_data/normalized/chembl34_stage1.jsonl.gz
            plus <output>.summary.json with the per-reason reject counts

EXPECTED RECORD COUNTS
    queried 1,313,178 -> written 1,134,902, over 113,181 assays.
    Rejected: chemistry_filter 129,759 (standardisation / >50 heavy atoms / PAINS),
    bad_sequence 31,195, unsupported_qualifier 14,632, exact_duplicate 2,690.

WHERE IT RUNS / COST
    One CPU task, ~8 cores worth of RDKit work is single-threaded here; ~6 h,
    ~30 GB RAM (the molregno -> standardized molecule cache).

RUN
    python scripts/data/11_extract_chembl_smallmol_stage1.py \
        $RPR_WORK/proxy_data/raw/chembl_34/chembl_34/chembl_34_sqlite/chembl_34.db \
        $RPR_WORK/proxy_data/normalized/chembl34_stage1.jsonl.gz
"""
import argparse
import gzip
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path

from chembl_structure_pipeline import standardizer
from rdkit import Chem, RDLogger
from rdkit.Chem import FilterCatalog

RDLogger.DisableLog("rdApp.*")
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
MEASUREMENT_TYPES = ("Ki", "Kd", "IC50", "XC50", "EC50", "AC50")


def pains_catalog() -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(params)


def canonicalize(smiles: str, catalog: FilterCatalog.FilterCatalog):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    try:
        molecule = standardizer.standardize_mol(molecule)
        molecule, excluded = standardizer.get_parent_mol(molecule)
        if excluded or molecule is None:
            return None
        # ChEMBL Structure Pipeline 1.2.2 can return a parent molecule whose
        # ring cache is unset under RDKit 2026; PAINS matching requires it.
        Chem.SanitizeMol(molecule)
        if molecule.GetNumHeavyAtoms() > 50 or catalog.HasMatch(molecule):
            return None
        return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True), molecule.GetNumHeavyAtoms()
    except Exception:
        return None


def normalize_relation(relation):
    value = (relation or "").strip()
    return value if value in {"=", "<", "<=", ">", ">="} else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("db", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    query = """
    SELECT act.activity_id, act.assay_id, act.molregno,
           act.standard_type, act.standard_relation, act.standard_value,
           act.standard_units, act.data_validity_comment,
           cs.canonical_smiles, COALESCE(vs.sequence, seq.sequence),
           COALESCE(vs.accession, seq.accession), vs.mutation,
           a.assay_type, a.description, td.pref_name, td.organism,
           act.src_id, a.src_id
    FROM activities act
    JOIN assays a ON a.assay_id = act.assay_id
    JOIN target_dictionary td ON td.tid = a.tid
    JOIN target_components tc ON tc.tid = td.tid
    JOIN component_sequences seq ON seq.component_id = tc.component_id
    JOIN compound_structures cs ON cs.molregno = act.molregno
    LEFT JOIN variant_sequences vs ON vs.variant_id = a.variant_id
    WHERE a.confidence_score = 9
      AND td.target_type = 'SINGLE PROTEIN'
      AND a.assay_type IN ('B', 'F')
      AND act.standard_type IN ('Ki', 'Kd', 'IC50', 'XC50', 'EC50', 'AC50')
      AND act.standard_units = 'nM'
      AND act.standard_value IS NOT NULL
      AND cs.canonical_smiles IS NOT NULL
      AND (act.data_validity_comment IS NULL OR act.data_validity_comment = '')
      AND COALESCE(act.potential_duplicate, 0) = 0
      AND (SELECT COUNT(*) FROM target_components tc2 WHERE tc2.tid = td.tid) = 1
    """
    cursor = con.execute(query)
    catalog = pains_catalog()
    molecule_cache = {}
    counts = Counter()
    seen = set()

    with gzip.open(args.output, "wt") as out:
        for row in cursor:
            counts["queried"] += 1
            (activity_id, assay_id, molregno, measurement_type, relation,
             value_nm, units, validity, smiles, sequence, accession, mutation,
             assay_type, assay_description, target_name, organism,
             activity_source_id, assay_source_id) = row
            sequence = (sequence or "").strip().upper()
            if not (20 <= len(sequence) <= 2000 and set(sequence) <= VALID_AA):
                counts["bad_sequence"] += 1
                continue
            try:
                value_nm = float(value_nm)
            except (TypeError, ValueError):
                counts["bad_value"] += 1
                continue
            if not math.isfinite(value_nm) or value_nm <= 0:
                counts["bad_value"] += 1
                continue
            relation = normalize_relation(relation)
            if relation is None:
                counts["unsupported_qualifier"] += 1
                continue
            if molregno not in molecule_cache:
                molecule_cache[molregno] = canonicalize(smiles, catalog)
            chemistry = molecule_cache[molregno]
            if chemistry is None:
                counts["chemistry_filter"] += 1
                continue
            canonical_smiles, heavy_atoms = chemistry
            dedup_key = (assay_id, sequence, canonical_smiles, measurement_type, relation, value_nm)
            if dedup_key in seen:
                counts["exact_duplicate"] += 1
                continue
            seen.add(dedup_key)
            record = {
                "source": "ChEMBL34",
                "activity_id": activity_id,
                "assay_id": assay_id,
                "molregno": molregno,
                "measurement_type": measurement_type,
                "qualifier": relation,
                "value_nM": value_nm,
                "value_log10_uM": math.log10(value_nm / 1000.0),
                "canonical_smiles": canonical_smiles,
                "heavy_atoms": heavy_atoms,
                "protein_sequence": sequence,
                "protein_accession": accession or "",
                "mutation_annotation": mutation or "",
                "assay_type": assay_type,
                "assay_description": assay_description or "",
                "target_name": target_name or "",
                "organism": organism or "",
                "activity_source_id": activity_source_id,
                "assay_source_id": assay_source_id,
            }
            out.write(json.dumps(record, separators=(",", ":")) + "\n")
            counts["written"] += 1
            if counts["queried"] % 250000 == 0:
                print(dict(counts), flush=True)
    con.close()
    report = args.output.with_suffix(args.output.suffix + ".summary.json")
    report.write_text(json.dumps(dict(counts), indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(counts), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
