<h1 align="center">RPR: Adapting Molecular Foundation Models for Macrocyclic Peptide Affinity Prediction via Robust Proxy Rehearsal [ICLR'27]</h1>

<p align="center">
  <b>Loka Li</b><sup>1</sup>, <b>Kun Zhang</b><sup>1,2</sup><br>
  <sup>1</sup>Mohamed bin Zayed University of Artificial Intelligence &nbsp;&nbsp; <sup>2</sup>Carnegie Mellon University
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=21u4Zq8BPu"><img src="https://img.shields.io/badge/ICLR%202027-OpenReview-8A2BE2.svg" alt="ICLR 2027 OpenReview"/></a>
  <a href="https://arxiv.org/pdf/2612.44769"><img src="https://img.shields.io/badge/arXiv-2612.44769-b31b1b.svg" alt="arXiv"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"/></a>
  <a href="https://huggingface.co/datasets/LokaLi/RPR-data"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Data-yellow.svg" alt="Hugging Face Data"/></a>
  <a href="https://huggingface.co/LokaLi/RPR-checkpoints"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-yellow.svg" alt="Hugging Face Checkpoints"/></a>
</p>

Code and data pipeline for **“Adapting Molecular Foundation Models for Macrocyclic
Peptide Affinity Prediction via Robust Proxy Rehearsal”** (ICLR 2027).

## 1. Overview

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

## 2. Released artifacts

| What | Where |
|---|---|
| **Code** (this repository) | <https://github.com/lokali/RPR> |
| **Processed data** — manifests, splits, family map, θ₀ loss cache, YAML records, MSAs, and the per-record predictions behind every cell of Table 3 | <https://huggingface.co/datasets/LokaLi/RPR-data> |
| **Checkpoints** — the fine-tuned affinity head for every row of the main table | <https://huggingface.co/LokaLi/RPR-checkpoints> |

## 3. RPR Methodology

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

## 4. Main results

Every method starts from Boltz-2 and trains only the affinity heads; the first row is the
released model, untouched. `Fam. ρ` is the median within-family Spearman correlation, the
statistic checkpoints are selected on (protocol IV, applied unchanged to every test set).
Arrows give the direction of improvement.

### 4.1 Single seed

Table 3 of the paper, in full. Trained with seed 2027.

<table>
<thead>
<tr>
  <th rowspan="2" align="left">Method</th>
  <th colspan="5" align="center">Small-molecule source (n = 1,909)</th>
  <th colspan="5" align="center">Macrocycle target (n = 2,379)</th>
  <th colspan="3" align="center">External (n = 1,533), ρ&uarr;</th>
</tr>
<tr>
  <th align="right">Fam. ρ&uarr;</th><th align="right">ρ&uarr;</th><th align="right">r&uarr;</th><th align="right">RMSE&darr;</th><th align="right">AUC&uarr;</th>
  <th align="right">Fam. ρ&uarr;</th><th align="right">ρ&uarr;</th><th align="right">r&uarr;</th><th align="right">RMSE&darr;</th><th align="right">AUC&uarr;</th>
  <th align="right">PpI_ba</th><th align="right">nc-PpI_ba</th><th align="right">All</th>
</tr>
</thead>
<tbody>
<tr><td align="left">Pretrained Boltz-2</td><td align="right">0.356</td><td align="right">0.455</td><td align="right">0.450</td><td align="right">1.308</td><td align="right">0.738</td><td align="right">0.050</td><td align="right">0.283</td><td align="right">0.293</td><td align="right">1.512</td><td align="right">0.625</td><td align="right">0.200</td><td align="right">0.190</td><td align="right">0.157</td></tr>
<tr><td align="left">FT</td><td align="right">0.249</td><td align="right">0.467</td><td align="right">0.440</td><td align="right">1.357</td><td align="right">0.723</td><td align="right">0.144</td><td align="right">0.237</td><td align="right">0.233</td><td align="right">1.591</td><td align="right">0.613</td><td align="right">0.273</td><td align="right">0.313</td><td align="right">0.300</td></tr>
<tr><td align="left">L²-SP</td><td align="right">0.261</td><td align="right">0.289</td><td align="right">0.324</td><td align="right">1.527</td><td align="right">0.664</td><td align="right">0.151</td><td align="right">0.161</td><td align="right">0.173</td><td align="right">1.684</td><td align="right">0.577</td><td align="right">0.194</td><td align="right">0.232</td><td align="right">0.202</td></tr>
<tr><td align="left">EWC</td><td align="right">0.340</td><td align="right">0.284</td><td align="right">0.321</td><td align="right">1.523</td><td align="right">0.656</td><td align="right">0.219</td><td align="right">0.251</td><td align="right">0.255</td><td align="right">1.653</td><td align="right">0.623</td><td align="right">0.179</td><td align="right">0.219</td><td align="right">0.170</td></tr>
<tr><td align="left">OD</td><td align="right">0.359</td><td align="right">0.400</td><td align="right">0.409</td><td align="right">1.365</td><td align="right">0.721</td><td align="right">0.165</td><td align="right">0.240</td><td align="right">0.262</td><td align="right">1.526</td><td align="right">0.604</td><td align="right">0.246</td><td align="right">0.286</td><td align="right">0.229</td></tr>
<tr><td align="left">UR</td><td align="right">0.307</td><td align="right">0.508</td><td align="right">0.477</td><td align="right">1.335</td><td align="right">0.759</td><td align="right">0.114</td><td align="right">0.216</td><td align="right">0.229</td><td align="right">1.559</td><td align="right">0.593</td><td align="right">0.152</td><td align="right">0.261</td><td align="right">0.181</td></tr>
<tr><td align="left">A-GEM</td><td align="right">0.292</td><td align="right">0.534</td><td align="right">0.488</td><td align="right">1.526</td><td align="right">0.768</td><td align="right">0.137</td><td align="right">0.149</td><td align="right">0.177</td><td align="right">1.730</td><td align="right">0.558</td><td align="right">0.214</td><td align="right">0.291</td><td align="right">0.237</td></tr>
<tr><td align="left"><b>RPR (ours)</b></td><td align="right"><b>0.485</b></td><td align="right"><b>0.611</b></td><td align="right"><b>0.593</b></td><td align="right"><b>1.144</b></td><td align="right"><b>0.814</b></td><td align="right"><b>0.255</b></td><td align="right"><b>0.312</b></td><td align="right"><b>0.324</b></td><td align="right"><b>1.497</b></td><td align="right"><b>0.640</b></td><td align="right"><b>0.316</b></td><td align="right"><b>0.323</b></td><td align="right"><b>0.317</b></td></tr>
</tbody>
</table>

RPR is best in all thirteen columns. Retention is where the baselines break down: of the
six, only OD ends above the pretrained model's source Fam. ρ at all (0.359 vs 0.356), and
it does so by 0.003, where RPR gains 0.129. The trade-off is visible along the table — the
two strongest baselines on the source proxy, A-GEM and UR (ρ 0.534 and 0.508), are the two
weakest trained methods on target Fam. ρ (0.137 and 0.114), while EWC, the best baseline on
the target, is among the weakest on source ρ.

`scripts/eval/make_main_table.py` prints this table as markdown and as LaTeX, and
regenerates it from the released per-record predictions — see *Check the published table* in §5 below.



### 4.2 Three seeds

Mean ± standard deviation over three training seeds (2027, 2029 and 2718), each selected
and scored by the same protocol. Boltz-2 is the untrained reference, so it has no spread.

<table>
<thead>
<tr>
  <th rowspan="2" align="left">Method</th>
  <th colspan="5" align="center">Small-molecule source (n = 1,909)</th>
  <th colspan="5" align="center">Macrocycle target (n = 2,379)</th>
  <th colspan="3" align="center">External (n = 1,533), &rho;&uarr;</th>
</tr>
<tr>
  <th align="right">Fam. &rho;&uarr;</th><th align="right">&rho;&uarr;</th><th align="right">r&uarr;</th><th align="right">RMSE&darr;</th><th align="right">AUC&uarr;</th>
  <th align="right">Fam. &rho;&uarr;</th><th align="right">&rho;&uarr;</th><th align="right">r&uarr;</th><th align="right">RMSE&darr;</th><th align="right">AUC&uarr;</th>
  <th align="right">PpI</th><th align="right">nc-PpI</th><th align="right">All</th>
</tr>
</thead>
<tbody>
<tr><td align="left">Boltz-2 (no FT)</td><td align="right">0.356</td><td align="right">0.455</td><td align="right">0.450</td><td align="right">1.308</td><td align="right">0.738</td><td align="right">0.050</td><td align="right">0.283</td><td align="right">0.293</td><td align="right">1.512</td><td align="right">0.625</td><td align="right">0.200</td><td align="right">0.190</td><td align="right">0.157</td></tr>
<tr><td align="left">FT</td><td align="right">0.276 <sub>±.04</sub></td><td align="right">0.462 <sub>±.02</sub></td><td align="right">0.446 <sub>±.01</sub></td><td align="right">1.350 <sub>±.02</sub></td><td align="right">0.726 <sub>±.01</sub></td><td align="right">0.177 <sub>±.03</sub></td><td align="right">0.262 <sub>±.06</sub></td><td align="right">0.263 <sub>±.07</sub></td><td align="right">1.564 <sub>±.09</sub></td><td align="right">0.623 <sub>±.03</sub></td><td align="right">0.272 <sub>±.01</sub></td><td align="right">0.278 <sub>±.04</sub></td><td align="right">0.282 <sub>±.02</sub></td></tr>
<tr><td align="left">L²-SP</td><td align="right">0.279 <sub>±.04</sub></td><td align="right">0.391 <sub>±.10</sub></td><td align="right">0.404 <sub>±.07</sub></td><td align="right">1.398 <sub>±.11</sub></td><td align="right">0.704 <sub>±.04</sub></td><td align="right">0.186 <sub>±.03</sub></td><td align="right">0.256 <sub>±.11</sub></td><td align="right">0.256 <sub>±.10</sub></td><td align="right">1.647 <sub>±.06</sub></td><td align="right">0.621 <sub>±.05</sub></td><td align="right">0.220 <sub>±.04</sub></td><td align="right">0.206 <sub>±.05</sub></td><td align="right">0.201 <sub>±.00</sub></td></tr>
<tr><td align="left">EWC</td><td align="right">0.351 <sub>±.03</sub></td><td align="right">0.378 <sub>±.08</sub></td><td align="right">0.390 <sub>±.06</sub></td><td align="right">1.398 <sub>±.12</sub></td><td align="right">0.701 <sub>±.04</sub></td><td align="right">0.182 <sub>±.03</sub></td><td align="right">0.290 <sub>±.09</sub></td><td align="right">0.289 <sub>±.08</sub></td><td align="right">1.584 <sub>±.07</sub></td><td align="right">0.637 <sub>±.04</sub></td><td align="right">0.210 <sub>±.06</sub></td><td align="right">0.247 <sub>±.03</sub></td><td align="right">0.194 <sub>±.03</sub></td></tr>
<tr><td align="left">OD</td><td align="right">0.404 <sub>±.05</sub></td><td align="right">0.519 <sub>±.10</sub></td><td align="right">0.504 <sub>±.08</sub></td><td align="right">1.248 <sub>±.10</sub></td><td align="right">0.776 <sub>±.05</sub></td><td align="right">0.184 <sub>±.04</sub></td><td align="right">0.200 <sub>±.14</sub></td><td align="right">0.228 <sub>±.12</sub></td><td align="right">1.624 <sub>±.18</sub></td><td align="right">0.590 <sub>±.07</sub></td><td align="right">0.241 <sub>±.01</sub></td><td align="right">0.293 <sub>±.06</sub></td><td align="right">0.241 <sub>±.03</sub></td></tr>
<tr><td align="left">UR</td><td align="right">0.384 <sub>±.07</sub></td><td align="right">0.567 <sub>±.05</sub></td><td align="right">0.538 <sub>±.05</sub></td><td align="right">1.230 <sub>±.09</sub></td><td align="right">0.790 <sub>±.03</sub></td><td align="right">0.171 <sub>±.05</sub></td><td align="right">0.265 <sub>±.04</sub></td><td align="right">0.275 <sub>±.04</sub></td><td align="right">1.570 <sub>±.01</sub></td><td align="right">0.622 <sub>±.03</sub></td><td align="right">0.230 <sub>±.08</sub></td><td align="right">0.320 <sub>±.05</sub></td><td align="right">0.246 <sub>±.06</sub></td></tr>
<tr><td align="left">A-GEM</td><td align="right">0.429 <sub>±.14</sub></td><td align="right">0.566 <sub>±.05</sub></td><td align="right">0.535 <sub>±.06</sub></td><td align="right">1.312 <sub>±.19</sub></td><td align="right">0.787 <sub>±.02</sub></td><td align="right">0.168 <sub>±.06</sub></td><td align="right">0.237 <sub>±.08</sub></td><td align="right">0.252 <sub>±.07</sub></td><td align="right">1.622 <sub>±.10</sub></td><td align="right">0.613 <sub>±.05</sub></td><td align="right">0.263 <sub>±.04</sub></td><td align="right">0.337 <sub>±.04</sub></td><td align="right">0.274 <sub>±.03</sub></td></tr>
<tr><td align="left"><b>RPR (ours)</b></td><td align="right"><b>0.455</b> <sub>±.04</sub></td><td align="right"><b>0.603</b> <sub>±.01</sub></td><td align="right"><b>0.587</b> <sub>±.01</sub></td><td align="right"><b>1.152</b> <sub>±.01</sub></td><td align="right"><b>0.807</b> <sub>±.01</sub></td><td align="right"><b>0.261</b> <sub>±.01</sub></td><td align="right"><b>0.310</b> <sub>±.03</sub></td><td align="right"><b>0.322</b> <sub>±.03</sub></td><td align="right"><b>1.509</b> <sub>±.04</sub></td><td align="right"><b>0.646</b> <sub>±.01</sub></td><td align="right"><b>0.288</b> <sub>±.04</sub></td><td align="right"><b>0.349</b> <sub>±.05</sub></td><td align="right"><b>0.294</b> <sub>±.06</sub></td></tr>
</tbody>
</table>

RPR is best in every column here too, and it is also the steadiest: ±0.01 on four of the
five source columns and on target Fam. ρ, where A-GEM swings by ±0.14 on source Fam. ρ and
OD by ±0.14 on target ρ.

## 5. Quick start of RPR

> **Choose any one of the four below.** They are four independent ways to arrive at the
> RPR row — alternatives, not steps — ordered here from cheapest to most complete. Pick
> the one that matches what you want to verify.

The baselines are covered by the same four, but not one-for-one: the first option already
regenerates **all eight rows** of the table at once, and the last builds the one data
pipeline every row trains on. Only the middle two are per-method, and those are exactly
routes **(A)** and **(B)** of [`baselines/README.md`](baselines/README.md) — see §6.

### ▸ Check the published table (no GPU, no download of the full bundle, ~1 min)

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

### ▸ Evaluate our RPR checkpoint (GPU, no training)

Download the data and the released affinity heads, then predict and score. Every row of
Table 3 has a checkpoint, so any of them can be reproduced without training.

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

The four evaluation sets are `target_test_v8` (macrocycles), `source_test` (small-molecule
proxy), and `pb_PpI_ba` / `pb_nc_PpI_ba` (external peptide benchmarks).

> Re-predicting will not reproduce the released prediction files digit for digit: the
> published files predate a fix that pins the featuriser's random conformer rotation.
> Twelve of the thirteen columns come out identical; target `Fam. ρ` reads 0.252 against
> the published 0.255. See [docs/EVALUATION.md](docs/EVALUATION.md).

### ▸ Train RPR from our released data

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

### ▸ Build the data from scratch, then train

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

Then continue from step 1 of *Train RPR from our released data* above.

## 6. Quick start of other baselines

Adapting a molecular foundation model to a new chemical modality *while retaining what it
already does well* is, as far as we know, not yet an established line of work. There is no
body of literature on continual or transfer learning for affinity prediction that we could
compare against directly, and none of the baselines below ships an implementation for this
setting. **We therefore implemented every one of them ourselves** — L²-SP, EWC, OD, UR and
A-GEM — inside the same fork, sharing the same data streams, the same frozen trunk, the
same optimizer and the same number of target gradient steps as our method. The only thing
that differs between the rows of Table 3 is the objective.

Each baseline follows the same two routes as RPR above — **(A)** predict with our released
checkpoint, or **(B)** train it yourself:

| Table 3 row | What it adds | Our implementation | (A) checkpoint | (B) train with |
|---|---|---|---|---|
| Pretrained Boltz-2 | — (no training) | — | *(none — it is `$BOLTZ_HOME/boltz2_aff.ckpt`)* | — |
| FT | — (plain fine-tuning) | — | `ft.ckpt` | `train.sh ft` |
| L²-SP | λ Σᵢ (θᵢ − θ₀ᵢ)² | [`param_anchor.py`](baselines/param_anchor.py) | `l2sp.ckpt` | `train.sh l2sp` |
| EWC | λ Σᵢ Fᵢ (θᵢ − θ₀ᵢ)² | [`param_anchor.py`](baselines/param_anchor.py), [`fisher.py`](baselines/fisher.py) | `ewc.ckpt` | `train.sh ewc` |
| OD | λ ‖f_θ − f_θ₀‖² on source batches | [`distill.py`](baselines/distill.py) | `od.ckpt` | `train.sh od` |
| UR | labelled source loss, 1:1 replay | the sampler, [`data/sample/assay.py`](boltz2_rpr/src/boltz/data/sample/assay.py) | `ur.ckpt` | `train.sh ur` |
| A-GEM | gradient projection against a source memory | [`agem.py`](baselines/agem.py) | `agem.ckpt` | `train.sh agem` |
| **RPR (ours)** | reference-relative excess, reweighted per family | [`group_dro.py`](baselines/group_dro.py) | `rpr.ckpt` | `train.sh rpr` |

```bash
# (A) evaluate a baseline from its released head — one GPU, no training
hf download LokaLi/RPR-checkpoints --local-dir /path/to/ckpt
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/ewc_target_test_v8.json \
    /path/to/ckpt/ewc.ckpt

# (B) train it instead — 4 GPUs, 10 epochs, ~20 h on A100-80GB
RPR_OUT=$RPR_RUNS/ewc_seed2027 TRAIN_SEED=2027 scripts/train/train.sh ewc
```

**[`baselines/`](baselines/) gives each algorithm a section of its own** — what it does,
its hyperparameters, and both commands — plus the caveats that matter for reproduction,
such as EWC without a Fisher being literally L²-SP, which is why we estimate a real
diagonal Fisher on the proxy and normalise it to mean 1 so that λ stays comparable.

## 7. Citation

```bibtex
@inproceedings{li2027rpr,
  title     = {Adapting Molecular Foundation Models for Macrocyclic Peptide
               Affinity Prediction via Robust Proxy Rehearsal},
  author    = {Li, Loka and Zhang, Kun},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=21u4Zq8BPu}
}
```

---

## Appendix

<details>
<summary><b>A1. Repository layout</b></summary>

```
baselines/           every objective in Table 3, one module each -- all ours
  group_dro.py         RPR: reference-relative excess + adaptive family weights
  param_anchor.py      L2-SP and EWC penalties
  fisher.py            diagonal Fisher for EWC
  distill.py           output distillation (OD)
  agem.py              A-GEM gradient projection
  README.md            what each one is, and how to run it both ways
boltz2_rpr/          Boltz-2 fork the above plug into (MIT, see NOTICE)
  src/boltz/model/models/boltz2.py       where every objective enters training_step
  src/boltz/data/sample/assay.py         assay-block sampler both streams are drawn with
  src/boltz/model/loss/*.py              re-export shims onto baselines/
  scripts/train/config_aff/              Hydra configs: one data group per arm
scripts/data/        the data pipeline, numbered in execution order
scripts/train/       one launcher for every arm of the main table
scripts/eval/        prediction, checkpoint selection (protocol IV), table assembly
figures/             the overview figures above
docs/                DATA.md, TRAINING.md, EVALUATION.md, NOTES.md
patches/             our diff against the upstream fork, for review
```

</details>

<details>
<summary><b>A2. Assembling the data root (<code>$RPR_DATA</code>)</b></summary>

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
<summary><b>A3. License and attribution</b></summary>

Our code is MIT-licensed (`LICENSE`). `boltz2_rpr/` is a modified snapshot of
[Boltz2_affinity](https://github.com/molecularinformatics/Boltz2_affinity), itself a fork
of [Boltz](https://github.com/jwohlwend/boltz), both MIT-licensed; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `patches/` for exactly what we
changed. ChEMBL (CC BY-SA 3.0), BindingDB, PDBBind, PPB-Affinity and PepBenchmark keep
their own licenses; the released data bundle contains derived records, not the databases.

</details>
