<h1 align="center">RPR: Adapting Molecular Foundation Models for Macrocyclic Peptide Affinity Prediction via Robust Proxy Rehearsal [ICLR'27]</h1>

<p align="center">
  <b>Loka Li</b><sup>1</sup>, <b>Kun Zhang</b><sup>1,2</sup><br>
  <sup>1</sup>Mohamed bin Zayed University of Artificial Intelligence &nbsp;&nbsp; <sup>2</sup>Carnegie Mellon University
</p>

<p align="center">
  <a href="https://openreview.net/"><img src="https://img.shields.io/badge/ICLR%202027-Accepted-8A2BE2.svg" alt="ICLR 2027"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"/></a>
  <a href="https://huggingface.co/datasets/LokaLi/RPR-data"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Data-yellow.svg" alt="Hugging Face Data"/></a>
  <a href="https://huggingface.co/LokaLi/RPR-checkpoints"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-yellow.svg" alt="Hugging Face Checkpoints"/></a>
</p>

Code and data pipeline for **“Adapting Molecular Foundation Models for Macrocyclic
Peptide Affinity Prediction via Robust Proxy Rehearsal”** (ICLR 2027).

**The problem in one sentence.** A molecular foundation model such as
[Boltz-2](https://github.com/jwohlwend/boltz) predicts small-molecule binding affinity
well but transfers poorly to macrocyclic peptides, and fine-tuning it on peptides
destroys the small-molecule ability it already had — so we want to **extend the model to
peptides while retaining what it knows about small molecules**, even though its original
pretraining corpus was never released and can only be approximated by a public *proxy*.

<p align="center">
  <img src="figures/rpr_overview.png" width="900"/>
</p>
<p align="center"><em>
<b>(a)</b> Boltz-2's curated affinity corpus is not public, so adaptation to macrocyclic
peptides rehearses a proxy rebuilt from ChEMBL and BindingDB, whose protein-family mix
differs from the original source. <b>(b)</b> Why the criterion matters: the family with the
highest <em>absolute</em> loss (A) has actually improved, while a low-loss family (B) has
degraded. Worst-group DRO protects A; RPR scores each family by its degradation
<em>relative to the pretrained model</em> and protects B — the quantity that provably
controls retention when family proportions are unknown.
</em></p>

RPR therefore combines target supervision with a **reference-relative** source penalty:
for each source record it charges only the loss increase *above the pretrained model's
own loss* on that record, aggregates it per protein family, and adaptively up-weights the
families that are degrading. Reference losses are cached once, so training needs neither
the pretraining corpus nor a second frozen model in memory.

This repository contains everything behind the paper's main table: our method, all seven
baselines, the complete data-construction pipeline, and the evaluation and
checkpoint-selection protocol.

## Released artifacts

| What | Where |
|---|---|
| **Code** (this repository) | <https://github.com/lokali/RPR> |
| **Processed data** — manifests, splits, family map, θ₀ loss cache, YAML records, MSAs, and the per-record predictions behind every cell of Table 3 | <https://huggingface.co/datasets/LokaLi/RPR-data> |
| **Checkpoints** — the fine-tuned affinity head for every row of the main table | <https://huggingface.co/LokaLi/RPR-checkpoints> |

## Quick start

Three routes, from cheapest to most complete. Pick the one that matches what you want to
verify.

### Route 0 — check the published table (no GPU, no download of the full bundle, ~1 min)

The data release ships the per-record predictions behind every cell of Table 3, so the
table regenerates and self-checks before you commit to anything. Only `metadata/` and
`eval/` are needed — about 300 MB of the 12 GB bundle.

```bash
conda env create -f env/environment.yml && conda activate boltz-rpr

hf download LokaLi/RPR-data --repo-type dataset --local-dir /tmp/rpr \
    --include 'metadata/*' 'eval/*'
python scripts/data/95_assemble_data_root.py --bundle /tmp/rpr --out /tmp/rpr-root
python scripts/eval/link_released_preds.py --release /tmp/rpr/eval --out /tmp/rpr-preds
RPR_DATA=/tmp/rpr-root python scripts/eval/make_main_table.py \
    --pred-dir /tmp/rpr-preds --check
```

This recomputes all thirteen metrics of all eight rows and compares them against the
published values. It prints `ok` per row and `all regenerated rows match the published
Table 3` at the end.

### Route 1 — evaluate our checkpoints yourself (GPU, no training)

Download the data and the released heads, then predict and score. Every method in the
paper has a checkpoint, so you can reproduce any row without training it.

```bash
export RPR_DATA=/path/to/data-root          # see "Assembling the data root" below
export BOLTZ_HOME=$HOME/.boltz              # must hold boltz2_aff.ckpt and mols/
export RPR_EVAL=/path/to/eval

hf download LokaLi/RPR-checkpoints --local-dir /path/to/ckpt

# one method x one test set; ~20 min on one A100 for the 2,379-record target set
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/rpr_target_test_v8.json \
    /path/to/ckpt/rpr.ckpt

python scripts/eval/make_main_table.py --pred-dir $RPR_EVAL/test --check
```

| Table 3 row | checkpoint | `<method>` for training |
|---|---|---|
| Pretrained Boltz-2 (no FT) | — (omit the argument: `$BOLTZ_HOME/boltz2_aff.ckpt`) | — |
| FT | `ft.ckpt` | `ft` |
| L²-SP | `l2sp.ckpt` | `l2sp` |
| EWC | `ewc.ckpt` | `ewc` |
| OD | `od.ckpt` | `od` |
| UR | `ur.ckpt` | `ur` |
| A-GEM | `agem.ckpt` | `agem` |
| **RPR (ours)** | `rpr.ckpt` | `rpr` |

The four evaluation sets are `target_test_v8` (macrocycles), `source_test` (small-molecule
proxy), and `pb_PpI_ba` / `pb_nc_PpI_ba` (external peptide benchmarks).

> Re-predicting will not reproduce the released prediction files digit for digit: the
> published files predate a fix that pins the featuriser's random conformer rotation.
> Twelve of the thirteen columns come out identical; target `Fam. ρ` reads 0.252 against
> the published 0.255. See [docs/EVALUATION.md](docs/EVALUATION.md).

### Route 2 — train from our released data

Skip the data construction and train any row on the processed streams we publish.

```bash
export RPR_DATA=/path/to/data-root
export RPR_RUNS=/path/to/runs
export RPR_EVAL=/path/to/eval
export RPR_OUT=$RPR_RUNS/rpr_seed2027

# 1. regenerate the trunk embeddings the affinity module consumes (~400 GPU-hours)
scripts/data/60_write_embeddings.sh

# 2. train (4 GPUs, 10 epochs, ~20 h on A100-80GB); swap rpr for ft/l2sp/ewc/od/ur/agem
TRAIN_SEED=2027 scripts/train/train.sh rpr

# 3. predict every checkpoint on the validation set, select one (protocol IV),
#    score the four test sets, assemble the table
scripts/eval/pipeline.sh                    # add LOCAL=1 to run without SLURM
```

Before spending GPU-days, smoke-test the launcher in about two minutes — see
[docs/TRAINING.md](docs/TRAINING.md).

### Route 3 — build the data from scratch, then train

[docs/DATA.md](docs/DATA.md) documents every step from a raw ChEMBL dump to the
training-ready streams of the paper's Table 2: what each step keeps, what it drops, how
many records it removes, and which of the paper's numbers it corrects. Every step is a
numbered script in `scripts/data/`, and each one can be checked against the released
artifact with its own `--verify` flag.

```bash
scripts/data/01_download_databases.sh
...                                          # steps 05-91, in numerical order
python scripts/data/40_split_target_family_disjoint_v8.py --verify
```

Then continue from step 1 of Route 2.

## How RPR works

<p align="center">
  <img src="figures/rpr_method.png" width="900"/>
</p>
<p align="center"><em>
<b>(a)</b> Once, before training: cluster the source proteins into families and cache each
source record's loss under the frozen pretrained model θ₀. <b>(b)</b> Each step draws either
a target or a source assay batch. Source records are charged only their <em>excess</em>
degradation over the cached reference, averaged per family, smoothed by an EMA, and turned
into family weights by an exponentiated-gradient update. Only the affinity module is
trained; the structural trunk stays frozen.
</em></p>

## Main results

Spearman ρ on the held-out source proxy, the macrocycle target, and two external peptide
benchmarks; `Fam. ρ` is the median within-family correlation. Single seed (2027), one
checkpoint-selection protocol applied unchanged to every test set.

| Method | Source Fam. ρ | Source ρ | Target Fam. ρ | Target ρ | External (All) |
|---|---|---|---|---|---|
| Pretrained Boltz-2 | 0.356 | 0.455 | 0.050 | 0.283 | 0.157 |
| FT | 0.249 | 0.467 | 0.144 | 0.237 | 0.300 |
| L²-SP | 0.261 | 0.289 | 0.151 | 0.161 | 0.202 |
| EWC | 0.340 | 0.284 | 0.219 | 0.251 | 0.170 |
| OD | 0.359 | 0.400 | 0.165 | 0.240 | 0.229 |
| UR | 0.307 | 0.508 | 0.114 | 0.216 | 0.181 |
| AGEM | 0.292 | 0.534 | 0.137 | 0.149 | 0.237 |
| **RPR (ours)** | **0.485** | **0.611** | **0.255** | **0.312** | **0.317** |

The full thirteen-column Table 3, including Pearson r, RMSE and AUC, is what
`make_main_table.py` prints.

## Citation

```bibtex
@inproceedings{li2027rpr,
  title     = {Adapting Molecular Foundation Models for Macrocyclic Peptide
               Affinity Prediction via Robust Proxy Rehearsal},
  author    = {Li, Loka and Zhang, Kun},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

---

<details>
<summary><b>Repository layout</b></summary>

```
boltz2_rpr/          Boltz-2 fork with the method and the baselines (MIT, see NOTICE)
  src/boltz/model/loss/group_dro.py      RPR objective + adaptive family weights
  src/boltz/model/loss/param_anchor.py   L2-SP and EWC penalties
  src/boltz/model/loss/fisher.py         diagonal Fisher for EWC
  src/boltz/model/loss/distill.py        output distillation (OD)
  src/boltz/model/loss/agem.py           A-GEM gradient projection
  src/boltz/data/sample/assay.py         assay-block sampler both streams are drawn with
  src/boltz/model/models/boltz2.py       where all of the above enter training_step
  scripts/train/config_aff/              Hydra configs: one data group per arm
scripts/data/        the data pipeline, numbered in execution order
scripts/train/       one launcher for every arm of the main table
scripts/eval/        prediction, checkpoint selection (protocol IV), table assembly
figures/             the overview figures above
docs/                DATA.md, TRAINING.md, EVALUATION.md
patches/             our diff against the upstream fork, for review
```

</details>

<details>
<summary><b>Assembling the data root (<code>$RPR_DATA</code>)</b></summary>

The data bundle is 12 GB. Four of its directories ship as archives, because 140,000 small
files download far more slowly than a few large ones — unpack them in place:

```bash
hf download LokaLi/RPR-data --repo-type dataset --local-dir /path/to/bundle
cd /path/to/bundle && tar -xzf yamls.tar.gz
for t in msa_a3m features_target features_source features_pepbench; do tar -xf $t.tar; done
sha256sum -c MANIFEST.sha256 --quiet      # checksums are of the unpacked tree
```

The bundle is laid out for downloading, not for running. One script turns it into the
tree the Hydra `paths=release` group and the evaluation scripts resolve. It is all
symlinks, so it costs no extra bytes, and it also expands the deduplicated MSA tensors
(39,978 per-record files collapse to 1,088 distinct contents, 27.3 GB → 1.0 GB).

```bash
python scripts/data/95_assemble_data_root.py --bundle /path/to/bundle --out $RPR_DATA
python scripts/data/95_assemble_data_root.py --out $RPR_DATA --verify   # later, anytime
```

`--verify` checks `$RPR_DATA` against every path the configs and the evaluation scripts
resolve, and ends with what the tree can do — regenerate the table, train, predict the
internal sets, predict the external benchmarks — so a partial download reads as a partial
capability rather than a failure. It fails only on an inconsistent tree: a dangling link
or a wrong record count, which otherwise surfaces much later, inside the data loader.

The uncropped trunk embeddings (7.2 TB) are **not** redistributable at that size; they are
regenerated by step 60 from the released YAML records and MSAs, which is the expensive
part of the pipeline (~400 GPU-hours). Each `.npz` is 99.3 % the pair representation `z`
of shape (1, 448, 448, 128), which the affinity module consumes, so there is nothing to
strip.

</details>

<details>
<summary><b>Known discrepancies between the paper and this code</b></summary>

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

</details>

<details>
<summary><b>License and attribution</b></summary>

Our code is MIT-licensed (`LICENSE`). `boltz2_rpr/` is a modified snapshot of
[Boltz2_affinity](https://github.com/molecularinformatics/Boltz2_affinity), itself a fork
of [Boltz](https://github.com/jwohlwend/boltz), both MIT-licensed; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `patches/` for exactly what we
changed. ChEMBL (CC BY-SA 3.0), BindingDB, PDBBind, PPB-Affinity and PepBenchmark keep
their own licenses; the released data bundle contains derived records, not the databases.

</details>
