# `scripts/data/` — the RPR data-construction pipeline

Every step from a raw ChEMBL dump to the two training-ready streams of the paper's
Table 2, plus the two external benchmark sets and the two cached artifacts (θ₀ losses,
Fisher diagonal) that RPR and the EWC baseline require.

Scripts are numbered in execution order. Gaps in the numbering are intentional —
they leave room for the manifest/chunking/clustering steps.

## Conventions

| Knob | Meaning | Default |
|---|---|---|
| `--root` / `$RPR_WORK` | working tree holding `peptides/`, `proxy_data/`, `peptide_ft6/`, `pepbench/`, `msa_local/` | the paper's path, documented in each file |
| `$BOLTZ_HOME` | Boltz cache; must hold `boltz2_aff.ckpt` and `mols/` | `~/.boltz` |
| `$BOLTZ_SRC` | Boltz source tree put on `PYTHONPATH` | `<release>/boltz2_rpr/src` |
| `--in` / `--out` | the per-step input and output | derived from `--root` |
| `${PYTHON:-python}` | interpreter the shell launchers call | `python` |

No script hardcodes an absolute path as its only option. SLURM launchers deliberately
name **no partition and no account** — `#SBATCH` cannot expand environment variables, so
pass them at submission time (`sbatch -p <partition> -A <account>`). Each launcher's
header documents the resources it actually needs and why. Log paths default to `logs/`
relative to the submission directory; override with `sbatch -o … -e …`.

## Steps

| # | Step | Inputs | Outputs | Where / cost | Paper quantity it fixes |
|---|---|---|---|---|---|
| 01 | `01_download_databases.sh` | network; local BindingDB / PDBBind / PPB copies | ChEMBL 34 `.db` (25 GB); presence checks for the other three | login node or CPU job, ~1 h | the snapshot provenance: ChEMBL **34** for the source proxy, ChEMBL **37** for the target peptides |
| 02 | `02_extract_chembl_peptides.py` | ChEMBL 37 `.db` | `chembl_peptides.json` | CPU, 4 min, 36 GB | 86,163 pairs / 2,168 proteins; ChEMBL = 67.4 % of the target stream |
| 03 | `03_extract_bindingdb_peptides.py` | `BindingDB_All.tsv` | `bindingdb_peptides_full.json` | CPU, 3 min | 38,062 pairs / 2,405 proteins; BindingDB = 31.6 % |
| 04 | `04_extract_pdbbind_peptides.py` | LigUnity PDBBind table | `pdbbind_peptides.json` | CPU, 2 min | 1,702 pairs / 714 proteins; PDBBind = 1.1 % |
| 05 | `05_extract_ppb_peptides.py` | `PPB-Affinity.xlsx` + RCSB FASTA | `ppb_peptides.json` | **login node** (network), 25 min | 487 pairs / 391 receptors; PPB contributes 0 % after step 17 |
| 06 | `06_merge_peptides.py` | the four JSONs above | `unified_peptides.json` | CPU, 10 min | 126,414 → 104,686 pairs after dedup (appendix steps 2–3) |
| 15 | `15_build_manifest_v6.py` | `unified_peptides.json` | `manifest_v6_final.json` | CPU | the featurised pool, 60,964 pairs / 2,769 proteins (appendix steps 1–4) |
| 16 | `16_finalize_pool.py` | `manifest_v6_final.json` | `manifest_v6_FINAL.json` | CPU, 30 min | appendix steps 5–6: −87 metal/boron, −373 below 50 after standardisation, −155 over the 256-token cap → 60,349 |
| 17 | `17_build_target_stream.py` | step 16 + step 06 + families | `manifest_target_v7.json`, `target_v7_families.json` | CPU, <1 min | appendix step 8: −40,364 non-macrocyclic → **19,985 pairs / 844 proteins / 10,442 ligands / 358 families**, median ring 23 |
| 11 | `11_extract_chembl_smallmol_stage1.py` | ChEMBL 34 `.db` | `chembl34_stage1.jsonl.gz` | CPU, ~6 h, 30 GB | 1,313,178 queried → 1,134,902 records / 113,181 assays |
| 13 | `13_extract_bindingdb_smallmol_stage1.py` | `BindingDB_All.tsv` + step 11 | `bindingdb_stage1.jsonl.gz` | CPU, ~10 h, 40 GB | 1,489,633 records / 32,713 assays, after removing 1,002,784 pairs ChEMBL already covers |
| 12 | `12_filter_assays.py` | step 11 / step 13 JSONL | `*_hit_to_lead.jsonl.gz`, `*_hit_discovery.jsonl.gz`, assay report | CPU, 4–6 h, 60 GB | Boltz-2 A.2.1 audit: ChEMBL 24,871 h2l assays / 652,238 records; BindingDB 13,524 / 955,282 |
| 18 | `18_build_family_fasta.py` | step 16 + steps 11/13 | `fam/all.fasta`, `fam/seqs.json`, `fam/src_assay_counts.json` | CPU, 40 min | 844 target + 3,522 source proteins to cluster jointly |
| 20 | `20_chunk_msa_fasta.py` | the protein sets of both streams | `v7_msa_chunks/chunk_*.fasta` | CPU | ~20 sequences per chunk |
| 21 | `21_run_colabfold_search.sh` | chunks + 1.4 TB ColabFold DB | `out_*/*.a3m` | **GPU SLURM array**, 0.46 GPU-h/seq, ≈500 GPU-h | 1,081 alignments, 27.3 GB; availability removes **nothing** from either stream |
| 30 | `30_cluster_families_mmseqs.sh` | `fam/all.fasta` | `fam/fam_cluster.tsv`, `fam/shared_fam_src_v7.json` | CPU | MMseqs2 at 30 % identity (`--min-seq-id 0.3 -c 0.5 --cov-mode 1`): target in 358 families, 248 rehearsable, **107 (30.1 %) not** |
| 19 | `19_build_source_stream.py` | step 17 budget + step 30 + steps 11/13 | `manifest_source_v7.json` | CPU, 40 min | the source proxy: **19,996 pairs / 517 proteins / 248 families**, drawn whole-assay breadth-first over families |
| 35 | `35_identity_audit.py` | both manifests + pepbench SMILES | `ligand_key_v7.json`, `exclusions_v7.json`, `ident_fail_v7.json` | CPU, ~1 h | one chemical identity for both streams; finds the 26 target pairs overlapping the external benchmarks |
| 36 | `36_split_ligand_blocks.py` | manifests + step 35 + families | `split_*_v7.json`, `block_map_*`, `family_alloc_*`, `train_family_map_*`, `*_names_v7.txt`, `split_report_v7.txt` | CPU, 5 min | the ligand-block split: target **81.7 / 9.0 / 9.4**, source **80.9 / 9.5 / 9.5**; source test = 1,909 records, 99.7 % from seen assays |
| 40 | `40_split_target_family_disjoint_v8.py` | step 36 inputs | the family-disjoint target split used in the experiments | CPU | the target split of the main tables |
| 50 | `50_build_yaml_records.py` | manifests + every a3m + prior inference trees | `v7_yamls_{t,s}/*.yaml`, `v7_{reuse,todo,blocked}_*.json` | CPU, 20 min | 39,981 records placed; `assay_id` in every YAML (without it the pairwise loss is silently zero) |
| 60 | `60_write_embeddings.sh` → `.py` | step 50 YAMLs, `$BOLTZ_HOME` | `v7_infer_{t,s}/boltz_results_*/…` | **GPU SLURM array**, 20 s/complex, ≈220 GPU-h, **7.2 TB** | 39,952 trunk embeddings (3 recycling / 50 sampling / 1 sample) |
| 70 | `70_consolidate.py` | step 60 + step 50 reuse map | `v7_consolidated_*/` + `manifest_all.json` | CPU, ~1 h | the consolidated corpus; symlinked, so shared records are counted once |
| 71 | `71_make_trainval_manifest.py` | step 70 + the split | `manifest_trainval.json` | CPU, seconds | keeps the test set and the 26 excluded pairs out of training |
| 80 | `80_cache_theta0_losses.sh` → `.py` | training config, source stream, `$BOLTZ_HOME` | `theta0_sh/theta0_loss_source_v7_sh{0..3}.json` | **GPU**, 4 shards × 6–10 h | per-record R_g(θ₀) over 16,175 source-train records |
| 81 | `81_merge_theta0_losses.py` | the four shards + `src_train_names_v7.txt` | **`theta0_loss_source_v7.json`** | CPU, seconds | **required by RPR** — without it the objective silently degrades to absolute group DRO |
| 85 | `85_estimate_fisher.py` | training config, source stream, `$BOLTZ_HOME` | **`fisher_v7.pt`** | **GPU**, 3–4 h | **required by EWC** — without it EWC silently equals L²-SP |
| 90 | `90_prep_pepbench.py` | PepBenchmark CSVs + every a3m | `{PpI_ba,nc-PpI_ba}/yamls_v7/*.yaml` | CPU, 10 min | the two external regression sets, 1,433 + 277 pairs; pAff → log10(µM) conversion |
| 91 | `91_consolidate_pepbench.py` | PepBenchmark inference output | `consolidated_v7/manifest_eval.json` | CPU, minutes | the record counts the external columns are computed over |

Steps 11–13 and 18–19 (the source side) are independent of steps 02–06 and 15–17 (the
target side) until step 18 needs the target protein list, so they can run in parallel.
Step 21 needs the protein lists of **both** streams, so run steps 17 and 19 before
chunking.

## What you can skip by downloading the released bundle

The released data bundle
(<https://huggingface.co/datasets/LokaLi/RPR-data>) contains the manifests, the splits,
the family map, the θ₀ loss cache, the YAML records and the MSAs. With it:

**Skippable — the bundle has the output:**

- **01–06** (raw database download and the peptide pool) — the bundle has
  `manifest_target_v7.json`.
- **11–13** (ChEMBL 34 / BindingDB normalisation, ~16 h of CPU and ~70 GB of RAM) and
  **12** (the assay audit) — the bundle has `manifest_source_v7.json`.
- **15–19** (pool finalisation, both stream draws, the joint FASTA).
- **21** (MSA generation, ≈500 GPU-h, and the 1.4 TB database build behind it) — the
  bundle ships the `a3m` files, 27.3 GB.
- **30, 35, 36, 40** (clustering, identity audit, both splits) — the bundle has
  `fam_cluster.tsv`, the split JSONs, the name lists and the family maps.
- **50** (YAML records) — the bundle ships them. Re-run only if you changed the MSA
  paths; the YAMLs reference alignments by absolute path.
- **80, 81** (the θ₀ reference pass, 4 × 6–10 GPU-h) — the bundle has
  `theta0_loss_source_v7.json`.
- **90** (PepBenchmark YAMLs).

**Not skippable — must be regenerated locally:**

- **60** (trunk embeddings). 7.2 TB is not redistributable at that size; this is
  ≈220 GPU-h and the expensive part of the pipeline.
- **70, 71** (consolidation and the train+val manifest) — they are a function of where
  step 60 wrote its output on *your* filesystem.
- **85** (`fisher_v7.pt`) — only if you intend to reproduce the EWC row. It depends on
  the consolidated corpus from step 70.
- **91** — same reason as 70, for the external benchmarks.

So a minimal reproduction is: download the bundle, then run **60 → 70 → 71**
(+ **85** for the EWC row, + the PepBenchmark inference and **91** for the external
columns), and go to `scripts/train/`.
