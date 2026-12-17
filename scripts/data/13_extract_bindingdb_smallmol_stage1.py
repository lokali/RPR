"""Step 13 -- normalize BindingDB small molecules, minus what ChEMBL 34 already covers.

WHAT THIS STEP DOES
    The appendix quotes Boltz-2 using BindingDB to "retain only records not already
    covered by ChEMBL", so this step loads every (protein sequence, canonical SMILES)
    pair written by step 11 and drops any BindingDB row that reproduces one.  The rest
    of the curation mirrors step 11: single-chain targets only (BindingDB's chain-count
    column must be 1, which is how "single protein" is expressed here), 20-2000 residue
    canonical-amino-acid sequences, the ChEMBL structure-curation pipeline with the
    > 50 heavy-atom cut and the PAINS catalog, nM values with a parsed qualifier.
    An approximate value ("~") is dropped rather than guessed at.

    The assay id is the row's DOI (falling back to the adjacent citation column).  A row
    with no DOI is dropped: without an assay key the record cannot enter the
    within-assay difference term at all, which is the supervision the source stream
    exists to provide.  All four measurement columns of a row are emitted separately,
    because one paper routinely reports more than one -- step 19 then keys the assay by
    (id, measurement type) so a Ki and an IC50 from one DOI never share an assay.

    The molecule cache is an LRU of 200,000 entries rather than unbounded: BindingDB has
    far more distinct ligands than ChEMBL and an unbounded cache does not fit in RAM.

INPUTS
    bindingdb_tsv      BindingDB_All.tsv (3,005,378 data rows; see step 01)
    chembl_normalized  chembl34_stage1.jsonl.gz from step 11

OUTPUTS
    output             bindingdb_stage1.jsonl.gz (+ .summary.json)

EXPECTED RECORD COUNTS
    3,005,378 rows -> 1,489,633 records written over 32,713 assays.
    Excluded ChEMBL pairs loaded: 945,097.  Rejected: covered_by_chembl 1,002,784,
    chemistry_filter 237,534, multichain 162,653, bad_sequence 81,230,
    exact_duplicate 27,110, missing_doi 4,730.

WHERE IT RUNS / COST
    One CPU task, ~10 h, ~40 GB RAM (the ChEMBL pair set plus the LRU cache).

RUN
    python scripts/data/13_extract_bindingdb_smallmol_stage1.py \
        $BINDINGDB_TSV \
        $RPR_WORK/proxy_data/normalized/chembl34_stage1.jsonl.gz \
        $RPR_WORK/proxy_data/normalized/bindingdb_stage1.jsonl.gz
"""
import argparse
import csv
import gzip
import json
import math
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path

from chembl_structure_pipeline import standardizer
from rdkit import Chem, RDLogger
from rdkit.Chem import FilterCatalog


RDLogger.DisableLog("rdApp.*")
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
MEASUREMENTS = ((8, "Ki"), (10, "Kd"), (9, "IC50"), (11, "EC50"))
VALUE_RE = re.compile(r"^\s*(<=|>=|<|>|~)?\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)")


def pains_catalog():
    parameters = FilterCatalog.FilterCatalogParams()
    parameters.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(parameters)


class MoleculeCache:
    def __init__(self, maximum=200000):
        self.maximum = maximum
        self.values = OrderedDict()
        self.catalog = pains_catalog()

    def get(self, smiles):
        if smiles in self.values:
            self.values.move_to_end(smiles)
            return self.values[smiles]
        result = None
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is not None:
            try:
                molecule = standardizer.standardize_mol(molecule)
                molecule, excluded = standardizer.get_parent_mol(molecule)
                if molecule is not None:
                    Chem.SanitizeMol(molecule)
                if (
                    not excluded and molecule is not None
                    and molecule.GetNumHeavyAtoms() <= 50
                    and not self.catalog.HasMatch(molecule)
                ):
                    result = (
                        Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True),
                        molecule.GetNumHeavyAtoms(),
                    )
            except Exception:
                pass
        self.values[smiles] = result
        if len(self.values) > self.maximum:
            self.values.popitem(last=False)
        return result


def parse_value(text):
    match = VALUE_RE.match(text or "")
    if not match:
        return None
    qualifier = match.group(1) or "="
    if qualifier == "~":
        return None
    value = float(match.group(2))
    if not math.isfinite(value) or value <= 0:
        return None
    return qualifier, value


def chembl_pairs(path):
    pairs = set()
    with gzip.open(path, "rt") as handle:
        for line in handle:
            record = json.loads(line)
            pairs.add((record["protein_sequence"], record["canonical_smiles"]))
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bindingdb_tsv", type=Path)
    parser.add_argument("chembl_normalized", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    excluded_pairs = chembl_pairs(args.chembl_normalized)
    counts = Counter(chembl_pairs=len(excluded_pairs))
    molecule_cache = MoleculeCache()
    seen = set()
    csv.field_size_limit(sys.maxsize)
    with args.bindingdb_tsv.open(newline="", errors="replace") as handle, gzip.open(args.output, "wt") as output:
        reader = csv.reader(handle, delimiter="\t")
        next(reader)
        for row in reader:
            counts["rows"] += 1
            if len(row) <= 38:
                counts["short_row"] += 1
                continue
            try:
                chains = int(row[37]) if row[37].strip() else 1
            except ValueError:
                counts["bad_chain_count"] += 1
                continue
            if chains > 1:
                counts["multichain"] += 1
                continue
            sequence = "".join(row[38].split()).upper()
            if not (20 <= len(sequence) <= 2000 and set(sequence) <= VALID_AA):
                counts["bad_sequence"] += 1
                continue
            chemistry = molecule_cache.get(row[1].strip())
            if chemistry is None:
                counts["chemistry_filter"] += 1
                continue
            canonical_smiles, heavy_atoms = chemistry
            if (sequence, canonical_smiles) in excluded_pairs:
                counts["covered_by_chembl"] += 1
                continue
            assay_id = row[17].strip() or row[18].strip()
            if not assay_id:
                counts["missing_doi"] += 1
                continue
            for column, measurement_type in MEASUREMENTS:
                parsed = parse_value(row[column] if column < len(row) else "")
                if parsed is None:
                    continue
                qualifier, value_nm = parsed
                key = (assay_id, sequence, canonical_smiles, measurement_type, qualifier, value_nm)
                if key in seen:
                    counts["exact_duplicate"] += 1
                    continue
                seen.add(key)
                record = {
                    "source": "BindingDB",
                    "record_id": row[0],
                    "assay_id": assay_id,
                    "measurement_type": measurement_type,
                    "qualifier": qualifier,
                    "value_nM": value_nm,
                    "value_log10_uM": math.log10(value_nm / 1000.0),
                    "canonical_smiles": canonical_smiles,
                    "heavy_atoms": heavy_atoms,
                    "protein_sequence": sequence,
                    "protein_accession": row[42].strip() if len(row) > 42 else "",
                    "mutation_annotation": "",
                    "target_name": row[6].strip(),
                    "organism": row[7].strip(),
                }
                output.write(json.dumps(record, separators=(",", ":")) + "\n")
                counts["written"] += 1
            if counts["rows"] % 500000 == 0:
                print(dict(counts), flush=True)
    report = args.output.with_suffix(args.output.suffix + ".summary.json")
    report.write_text(json.dumps(dict(counts), indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(counts), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
