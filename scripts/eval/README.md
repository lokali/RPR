# Evaluation

This directory reproduces the paper's evaluation chain: from trained runs to Table 3.

```
scripts/eval/
  pipeline.sh            orchestrates the four stages below
  predict.sh             one model x one evaluation set (SLURM or local)
  predict.py             the prediction itself (affinity head over cached embeddings)
  select_checkpoint.py   protocol IV: pick one checkpoint per run on clean validation
  score.py               metrics and the family-paired bootstrap for one prediction file
  make_main_table.py     assembles Table 3 from the test prediction JSONs
```

## Environment

| variable | meaning |
| --- | --- |
| `RPR_DATA` | the released data tree (manifests, consolidated streams, cached embeddings, `fam/`, `pepbench/`) |
| `BOLTZ_HOME` | Boltz cache holding `boltz2_aff.ckpt` and `mols/` (normally `~/.boltz`) |
| `RPR_RUNS` | directory of training runs, one subdirectory per run (each run's `RPR_OUT`) |
| `RPR_EVAL` | where predictions, the selection file and the table are written |
| `PYTHON` | interpreter to use (default `python`) |
| `LOCAL` | `1` runs every prediction sequentially instead of submitting to SLURM |
| `SEED` | the training seed in the run and file names (default `2027`) |

No absolute path from the authors' cluster is baked into any of these scripts; the
hydra configs read the same three variables through the `paths=release` group.

Run directories are expected to be named `<method>_seed<seed>`, e.g. `rpr_seed2027`,
which is what `scripts/train/train.sh` writes when `RPR_OUT` follows that convention.
`<method>` is the `train.sh` method argument, and `make_main_table.py` maps it to the
paper's row names.

## The four stages

```bash
export RPR_DATA=/data/rpr BOLTZ_HOME=~/.boltz
export RPR_RUNS=/scratch/runs RPR_EVAL=/scratch/eval
scripts/eval/pipeline.sh                 # all four stages, SLURM
LOCAL=1 scripts/eval/pipeline.sh 2 3 4   # same thing, sequential, no scheduler
```

**Stage 1 — wait for training.** Every arm runs its full ten epochs (early stopping is
disabled, see `scripts/train/train.sh`), so the pipeline simply waits for the training
jobs to leave the queue and then reports the last step each run reached. With `LOCAL=1`
the stage is skipped: training is assumed to be finished.

**Stage 2 — validation prediction over every retained checkpoint.** Each retained
checkpoint of each run (`save_top_k=3` plus the final one, **including `last.ckpt`**)
is predicted on the **complete** target validation set (2,064 records) with
pocket augmentation disabled, writing `$RPR_EVAL/val/<run>_s<step>.json`.
This is the expensive stage: #runs x #checkpoints single-GPU jobs of a few hours.

> `last.ckpt` is included on purpose. For several runs — RPR among them — the final step
> exists *only* as `last.ckpt`, because `save_top_k=3` had already evicted its step-named
> twin, and the published RPR checkpoint is exactly that final step (7760). Excluding it,
> as an earlier version of this pipeline did, makes the paper's own RPR row unreachable.
> Its step is read from the checkpoint's `global_step` rather than from its file name.

**Stage 3 — checkpoint selection (protocol IV).** `select_checkpoint.py` scores every
file from stage 2 by the median within-family Spearman correlation over families with at
least ten labelled records, and selects, per run, the checkpoint with the highest value.
The result is `$RPR_EVAL/selection.json` = `{run: step}`, with the full per-step scores
in `selection_scores.json`.

**Stage 4 — test prediction and the table.** The selected checkpoint of each run is
predicted, unchanged, on the four test sets — `target_test_v8` (2,379),
`source_test` (1,909), `pb_PpI_ba` (1,256), `pb_nc_PpI_ba` (277) — into
`$RPR_EVAL/test/<run>_<set>.json`, together with the `theta_0` baseline
(`theta0_<set>.json`, no checkpoint at all). `make_main_table.py` then prints Table 3 as
markdown and as LaTeX.

## Why selection uses the clean validation set

Training also produces a validation signal, and it is unusable for checkpoint selection:
it is computed on 200 batches (`trainer.limit_val_batches=200`) with the pocket
augmentation still switched on. In the predecessor of this pipeline that noise selected
the wrong checkpoint for 10 of 11 methods — the selected step did not even
monotonically track the held-out family statistic. Stage 2 therefore re-predicts every
retained checkpoint on the *entire* validation set with augmentation off. The cost is
one extra forward pass per checkpoint (the trunk is never re-run — see below), and the
failure mode disappears.

Two further choices, both deliberate:

* **Per-family median, not a pooled correlation.** The selection statistic is the same
  statistic the paper reports (Fam. ρ). Pooled correlations on this corpus fluctuate by
  roughly 4.5x across splits, because a handful of large families dominate them; the
  per-family median does not.
* **Selection never looks at test data.** The rule is fixed before any test prediction
  runs, and the selected checkpoint is used unchanged on all four test sets.

## Why prediction reads cached embeddings

`predict.py` runs only the affinity head on the embeddings cached in the data release.
Re-running `boltz predict` per model would recompute the trunk and the structure
diffusion for every record of every model — hundreds of GPU-hours for a dozen models
over four sets — and would also feed the head *different* inputs from the ones training
saw. Reading the same cache keeps cropper, `max_tokens` and featurisation identical to
training. Two knobs exist for comparing against the `boltz predict` path
(`PRED_USE_KERNELS=1`, `PRED_BF16=1`); the published numbers use neither.

## Metric conventions

Labels are log10(IC50 in µM): **smaller is stronger binding**. Actives are `label < 0`
(sub-micromolar), and every ranking metric ranks by ascending prediction.

* **Fam. ρ** — median Spearman over test families with ≥ 10 labelled records (36 source
  and 29 target families). Families whose correlation is undefined (constant prediction
  or constant label) are dropped from the median, not counted as zero.
* **ρ, r, RMSE, AUC** — over all labelled records of the set. RMSE includes censored
  records; the censoring-aware re-evaluation is a separate appendix table.
* **Censored labels** (a `>` qualifier, 17.6% of the target corpus) are lower bounds.
  They keep their place in the ranking metrics, because a lower bound still orders
  correctly against a clearly weaker binder, and `score.py`'s `metrics()` can drop them
  from RMSE when given a `censored` mask — the main table calls it without one.
* **Bootstrap resampling unit.** `score.py --baseline` resamples *families* for the
  internal test sets. For the external benchmarks it resamples **protein sequences**
  instead: only 15.5% of PpI_ba and 6.8% of nc-PpI_ba records fall into any v7 MMseqs
  family, so reusing the family partition would put almost everything into one "unknown
  family" bucket and the resampling unit would be meaningless.
* **External "All"** is the Spearman over the two external sets pooled into a single
  1,533-record vector — not the mean of the two per-set correlations.

## Reproducing each row of Table 3

Rows map to `train.sh` methods and to prediction file names as follows.

| Table 3 row | `train.sh <method>` | file key |
| --- | --- | --- |
| Pretrained Boltz-2 (no FT) | — (no training) | `theta0` |
| FT | `ft` | `ft` |
| L²-SP | `l2sp` | `l2sp` |
| EWC | `ewc` | `ewc` |
| OD | `od` | `od` |
| UR | `ur` | `ur` |
| AGEM | `agem` | `agem` |
| RPR (ours) | `rpr` (η = 0.4) | `rpr` |

For one adapted row, e.g. RPR:

```bash
# 1. train
TRAIN_SEED=2027 RPR_OUT=$RPR_RUNS/rpr_seed2027 scripts/train/train.sh rpr

# 2. validate every retained checkpoint, 3. select, 4. test + table
RUNS=rpr_seed2027 scripts/eval/pipeline.sh 2 3 4
```

**The pretrained row needs no checkpoint and no selection.** `predict.sh` with no third
argument loads `cfg.pretrained` = `$BOLTZ_HOME/boltz2_aff.ckpt`, i.e. θ₀ as released:

```bash
for S in target_test_v8 source_test pb_PpI_ba pb_nc_PpI_ba; do
  scripts/eval/predict.sh "$S" "$RPR_EVAL/test/theta0_$S.json"
done
```

Stage 4 of `pipeline.sh` does exactly this, so the row comes for free when the pipeline
is run whole. θ₀ is seed-independent: one set of predictions serves every seed.

Once all eight rows' test predictions are in one directory:

```bash
python scripts/eval/make_main_table.py --pred-dir $RPR_EVAL/test --seed 2027
```

`--check` additionally compares the regenerated table against the published Table 3
(all 8 x 13 cells, tolerance 0.002 = the rounding of the three printed decimals):

```bash
python scripts/eval/make_main_table.py --pred-dir $RPR_EVAL/test --seed 2027 --check
```

Incomplete prediction files are fatal by default (each set's expected record count is
checked), so a killed job cannot silently turn into a row computed on a subset; pass
`--allow-partial` to downgrade that to a warning.

## Per-set detail

`score.py` reports one prediction file in more detail than the main table: the
heavy-atom strata, enrichment factors at 0.5 / 1 / 5 percent, and a paired bootstrap of
the AUC difference against a baseline file.

```bash
python scripts/eval/score.py $RPR_EVAL/test/rpr_seed2027_target_test_v8.json \
    --stream target --baseline $RPR_EVAL/test/theta0_target_test_v8.json --boot 2000
```

`--stream` selects the grouping and the strata: `target`, `source`, `pb_PpI_ba` or
`pb_nc_PpI_ba`. The source stream is cut at its own heavy-atom terciles rather than at
the target's 60/90 boundaries — its median ligand has about 28 heavy atoms against the
target's 84, so the fixed cutoffs would push over ninety percent of it into one bin. The
pre-registered "recallable vs non-recallable source families" stratification is printed
only when it is non-empty, which it never is under this split: the replay pool is
sampled per record but covers all 248 source families at the family level.
