"""Step 12 -- apply Boltz-2's assay-level filters to the normalized affinity records.

WHAT THIS STEP DOES
    Groups the step-11 / step-13 records by assay id and applies the two regimes of
    Boltz-2 Appendix A.2.1.

    Hit-to-lead (the regression regime RPR actually uses): drop assays containing any
    activity below 1e-6 uM (an impossible unit), then require >= 10 eligible
    measurements, >= 10 distinct activity values, a unique-to-total ratio >= 0.2, an
    activity standard deviation >= 0.25 log units, and a sampled mean pairwise Tanimoto
    >= 0.25 (a congeneric series, not a grab bag).  "Eligible" excludes left-censored
    records ("<", "<=") and right-censored ones below 10 uM, since neither constrains
    the value enough to enter a difference.

    Hit-discovery (the binary regime, reported but not used by RPR, which adapts the
    regression head): >= 100 records and mean pairwise Tanimoto < 0.25, labelled 1 for
    an exact measurement below 2 uM and 0 for a right-censored one.

    Tanimoto is sampled over at most 256 unique ligands per assay to keep the pairwise
    cost bounded; the report records both the eligible-subset and the all-records value.

INPUTS
    input       gzipped JSONL from step 11 or step 13
    output_dir  where the two filtered streams and the report go
    --prefix    file-name prefix (chembl34 / bindingdb)

OUTPUTS
    <prefix>_hit_to_lead.jsonl.gz, <prefix>_hit_discovery.jsonl.gz,
    <prefix>_assay_filter_report.json (per-assay criteria values and pass flags)

EXPECTED RECORD COUNTS
    ChEMBL 34 : 1,134,902 records over 113,181 assays
                -> 652,238 hit-to-lead records from 24,871 assays
                -> 76,360 hit-discovery records from 420 assays
    BindingDB : 1,489,633 records over 32,713 assays
                -> 955,282 hit-to-lead records from 13,524 assays
                -> 51,433 hit-discovery records from 276 assays

    NOTE: steps 18/19 re-derive the hit-to-lead criteria themselves, straight from the
    step-11/13 JSONL, so that the assay key can include the measurement type (see
    step 19).  This step is the auditable per-assay report of the same criteria; the
    Tanimoto rule is reported here and, as step 19's docstring says, is *not* applied
    to the drawn corpus.

WHERE IT RUNS / COST
    One CPU task, ~4 h for ChEMBL, ~6 h for BindingDB; ~60 GB RAM (all records of one
    source are held grouped by assay).

RUN
    python scripts/data/12_filter_assays.py \
        $RPR_WORK/proxy_data/normalized/chembl34_stage1.jsonl.gz \
        $RPR_WORK/proxy_data/filtered/chembl34 --prefix chembl34
    python scripts/data/12_filter_assays.py \
        $RPR_WORK/proxy_data/normalized/bindingdb_stage1.jsonl.gz \
        $RPR_WORK/proxy_data/filtered/bindingdb --prefix bindingdb
"""
import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
FP_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def mean_pairwise_tanimoto(smiles_values, maximum=256):
    unique = sorted(set(smiles_values))[:maximum]
    fps = []
    for smiles in unique:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is not None:
            fps.append(FP_GENERATOR.GetFingerprint(molecule))
    if len(fps) < 2:
        return 1.0
    total = 0.0
    pairs = 0
    for index, fingerprint in enumerate(fps[1:], 1):
        similarities = DataStructs.BulkTanimotoSimilarity(fingerprint, fps[:index])
        total += sum(similarities)
        pairs += len(similarities)
    return total / pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--prefix", default="chembl34")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    assays = defaultdict(list)
    with gzip.open(args.input, "rt") as handle:
        for line in handle:
            record = json.loads(line)
            assays[str(record["assay_id"])].append(record)

    hit_to_lead_path = args.output_dir / f"{args.prefix}_hit_to_lead.jsonl.gz"
    hit_discovery_path = args.output_dir / f"{args.prefix}_hit_discovery.jsonl.gz"
    summaries = []
    kept_h2l = kept_hd = 0
    with gzip.open(hit_to_lead_path, "wt") as h2l_out, gzip.open(hit_discovery_path, "wt") as hd_out:
        for assay_id in sorted(assays):
            original = assays[assay_id]
            values_uM = [record["value_nM"] / 1000.0 for record in original]
            impossible_unit = any(value < 1e-6 for value in values_uM)
            eligible = [
                record for record in original
                if record["qualifier"] not in {"<", "<="}
                and not (
                    record["qualifier"] in {">", ">="}
                    and record["value_nM"] / 1000.0 < 10.0
                )
            ]
            values = np.asarray([record["value_log10_uM"] for record in eligible], dtype=float)
            unique_count = len(set(values.tolist()))
            unique_ratio = unique_count / len(values) if len(values) else 0.0
            standard_deviation = float(values.std()) if len(values) else math.nan
            tanimoto_h2l = mean_pairwise_tanimoto(
                [record["canonical_smiles"] for record in eligible]
            )
            tanimoto_all = mean_pairwise_tanimoto(
                [record["canonical_smiles"] for record in original]
            )
            h2l_pass = (
                not impossible_unit
                and len(eligible) >= 10
                and unique_count >= 10
                and unique_ratio >= 0.2
                and standard_deviation >= 0.25
                and tanimoto_h2l >= 0.25
            )
            hd_pass = (
                not impossible_unit
                and len(original) >= 100
                and tanimoto_all < 0.25
            )
            if h2l_pass:
                for record in eligible:
                    record["proxy_regime"] = "hit_to_lead"
                    h2l_out.write(json.dumps(record, separators=(",", ":")) + "\n")
                    kept_h2l += 1
            if hd_pass:
                for record in original:
                    value_uM = record["value_nM"] / 1000.0
                    if record["qualifier"] in {">", ">="}:
                        label = 0
                    elif record["qualifier"] == "=" and value_uM < 2.0:
                        label = 1
                    else:
                        continue
                    record["proxy_regime"] = "hit_discovery"
                    record["binary_label"] = label
                    hd_out.write(json.dumps(record, separators=(",", ":")) + "\n")
                    kept_hd += 1
            summaries.append({
                "assay_id": assay_id,
                "raw_records": len(original),
                "eligible_records": len(eligible),
                "unique_values": unique_count,
                "unique_ratio": unique_ratio,
                "activity_std": standard_deviation,
                "sampled_mean_pairwise_tanimoto_h2l": tanimoto_h2l,
                "sampled_mean_pairwise_tanimoto_all": tanimoto_all,
                "impossible_unit_flag": impossible_unit,
                "hit_to_lead_pass": h2l_pass,
                "hit_discovery_pass": hd_pass,
            })

    report = {
        "input_records": sum(len(records) for records in assays.values()),
        "input_assays": len(assays),
        "hit_to_lead_records": kept_h2l,
        "hit_discovery_records": kept_hd,
        "assays": summaries,
    }
    (args.output_dir / f"{args.prefix}_assay_filter_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "assays"}, indent=2))


if __name__ == "__main__":
    main()
