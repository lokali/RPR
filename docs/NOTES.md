# Release notes: where this code and the paper differ

Collected while preparing the open-source release. None of it changes a number in
Table 3; it is recorded so that a reader who re-runs the pipeline is not surprised.

Found while preparing the release, and recorded here rather than quietly fixed:

| Paper | Code | Where |
|---|---|---|
| ChEMBL **v34** for both streams | target stream was extracted against **ChEMBL 37**; only the source proxy used v34 | `scripts/data/01_download_databases.sh` |
| source proxy: **518** proteins, **19,993** pairs | the draw yields **517** proteins and **19,996** pairs; three records (`s6_001656/1658/1695`) have no features and are dropped downstream, giving 19,993 | `scripts/data/19_build_source_stream.py` |
| Table 2 "MSA (GB) 15.2 / 12.1" | these are the processed per-record MSA **tensors**, 96.5 % of which are duplicates (1.0 GB of distinct content); the referenced a3m inputs are 4.9 GB | data bundle `msa_npz/` |
| PPB-Affinity "passes the earlier filters but none of its entries are macrocyclic" | true, but partly by construction: peptide ligands are approximated as **linear** SMILES, so no PPB entry can carry a ≥12-membered ring | `scripts/data/05_extract_ppb_peptides.py` |
| the A.2.1 hit-to-lead criteria as one filter | `12_filter_assays.py` writes an auditable per-assay report that the stream builder does not read; step 19 re-derives the same criteria so it can key assays by (id, measurement type). The Tanimoto ≥ 0.25 rule is applied in step 12 only | `scripts/data/12_filter_assays.py`, `19_build_source_stream.py` |
| censored labels "dropped from RMSE" (a comment in the original scoring module) | no caller ever passes the censoring mask, so every published RMSE is over all labelled records — which is what the appendix itself states | `scripts/eval/score.py` |
| Table 3 as exactly reproducible numbers | the reference conformer was randomly rotated per record from torch's unseeded generator, so re-predicting a checkpoint moved each prediction by ~0.01 and **Fam. ρ by up to 0.05**; the pooled metrics moved by <0.001. `predict.sh` now pins it (`RPR_FEATS_SEED`) and two runs agree bit for bit, but that does not reproduce the published prediction files digit for digit | [docs/EVALUATION.md](docs/EVALUATION.md) |

One step could not be reconstructed exactly: the **scan order of the 352 non-forced
protein families** in the family-disjoint target split. Its generator no longer exists.
The order was instead *recovered* from the published artifacts (both manifests store
records grouped by family in allocation order) and is shipped as frozen data in
`scripts/data/assets/family_scan_order_v8.json`; everything else about the split is
recomputed, and the script asserts on every run that the frozen order and the documented
allocation rule agree. With it, the split reproduces `val_names_v8.txt` and the two v8
manifests byte for byte.
