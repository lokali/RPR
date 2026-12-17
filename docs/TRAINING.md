# Training

All eight rows of the paper's main table run in the same code and differ only in the
terms listed below. Only the two affinity heads are trained (**about 8.7 M
parameters**); the trunk and the confidence module stay frozen, and the trunk features
come from the cached embeddings of [DATA.md](DATA.md) step 60.

## Prerequisites

```bash
conda env create -f env/environment.yml && conda activate boltz-rpr
export BOLTZ_HOME=$HOME/.boltz     # boltz2_aff.ckpt + mols/ (the CCD store)
export RPR_DATA=/path/to/RPR-data  # the released data tree
export RPR_OUT=/path/to/runs/<run name>
```

`RPR_DATA` must contain the consolidated streams (`v7_consolidated_target`,
`v7_consolidated_source`), the split files (`val_names_v8.txt`,
`src_val_names_v7.txt`), the family map (`family_index_source_v7.json`), the θ₀ loss
cache (`theta0_loss_source_v7.json`) and, for EWC, `fisher_v7.pt`. The Hydra `paths`
group `release` resolves every path from these three variables; no absolute path from
our cluster survives in the configs.

Build that tree from the HuggingFace download with
`scripts/data/95_assemble_data_root.py` (see [DATA.md](DATA.md)), and check it with the
same script's `--verify`, which lists every path the configs resolve and says which ones
are missing. One thing it cannot supply is `v7_consolidated_*/embeddings/`: that is the
7.2 TB cache, built by step 60.

### Smoke-test before committing GPU-days

A full row is ~20 GPU-hours. Four steps on one GPU exercise the configs, the data root,
the embedding cache and the objective, and take minutes:

```bash
NGPU=1 SPE=20 TRAIN_SEED=2027 RPR_OUT=/tmp/smoke EXTRA_ARGS="+trainer.limit_train_batches=4 ++trainer.limit_val_batches=2"   scripts/train/train.sh rpr 1
```

It should print the method banner, resolve `data=replay_dro_v8on`, report the θ₀
reference losses and the family map it loaded, run four steps with two validation
batches, and write checkpoints under `$RPR_OUT/csv/version_0/checkpoints/`. The numbers
mean nothing; the absence of a traceback and the presence of those checkpoints is the
point. `EXTRA_ARGS` is appended to the Hydra command line after everything the launcher
sets, so it can override any of it.

## One command per row

```bash
TRAIN_SEED=2027 scripts/train/train.sh <method> [max_epochs]
```

| Table 3 row | `<method>` | Data config | Additional term | Hyperparameters |
|---|---|---|---|---|
| Pretrained Boltz-2 | — | — | — | no training; evaluate `$BOLTZ_HOME/boltz2_aff.ckpt` directly |
| FT | `ft` | `target_v8on` | — | — |
| L²-SP | `l2sp` | `target_v8on` | λ Σᵢ(θᵢ−θ₀ᵢ)² | λ = 1 |
| EWC | `ewc` | `target_v8on` | λ Σᵢ Fᵢ(θᵢ−θ₀ᵢ)² | λ = 2; Fisher from 3,000 source batches |
| OD | `od` | `replay_v8on` | λ‖f_θ − f_θ₀‖² on source batches | λ = 1; source:target = 1:1 |
| UR | `ur` | `replay_v8on` | labelled loss on source batches | source:target = 1:1 |
| AGEM | `agem` | `replay_v8on` | A-GEM gradient projection | memory of 32 source batches |
| **RPR (ours)** | `rpr` | `replay_dro_v8on` | Eq. 5 | λ = 1, ε = 0, ρ = 0.9, **η = 0.4**, G = 248 |

Ablations (Table 4) and the appendix arms use the same launcher: `rpr_eta0`
(frozen uniform weights), `rpr_eta1`, `rpr_abs` (absolute instead of
reference-relative), `rpr_target` (group DRO over target families, no rehearsal),
`sourceonly`, `fam50_ur`, `fam50_rpr`. `PAIRWISE=off` reruns any arm without the
within-assay pairwise term.

> **η = 0.4 in the main table, η = 1.0 elsewhere.** The main table and the ablation use
> the step size chosen by the sweep (Table 6); the other hyperparameter studies were run
> at η = 1.0 and are reported as such. `scripts/train/train.sh rpr` defaults to 0.4;
> override with `DRO_ETA=1.0`.

## The budget: equal target exposure

Target-only arms (FT, L²-SP, EWC) draw **7,758** examples per epoch; rehearsal arms draw
**15,516** with a 1:1 source–target mixture. Both therefore see about **five target
passes**, while rehearsal arms additionally draw 77,580 source examples. This matches
*target exposure*, not total draws and not computation — the paper says so explicitly,
and `EQTGT=up` in the launcher implements the other choice (equal passes at double cost)
if you want to check it.

Early stopping is **disabled**: every run completes all 10 epochs and the checkpoint is
chosen afterwards on the clean validation set. The in-training validation signal (200
batches with random pocket augmentation) is noisy enough to stop different methods
anywhere between epoch 4 and 5.5, which would entangle the training budget with the
method identity — in an earlier round it selected the wrong checkpoint for 10 of 11
arms. See [EVALUATION.md](EVALUATION.md).

## Optimisation (identical for every arm)

Adam (β₁ = 0.9, β₂ = 0.95, ε = 10⁻⁸, no weight decay), peak LR 10⁻⁴ after 200 linear
warm-up steps, × 0.95 every 2,000 steps after step 2,000. Four GPUs × 5 complexes per
step (effective batch 20), at most 352 tokens per complex, bf16 mixed precision,
gradient-norm clipping at 10. Affinity loss weights: absolute 0.5, pairwise 2.0, binary
1.0, with a Huber absolute term (δ = 0.5), a focal binary term (α = 0.25, γ = 2) and a
within-assay pairwise term capped at 50 pairs.

`max_tokens` is 352 rather than 512 because batch 5 × L ≈ 413 runs out of memory in the
backward pass (triangle attention is ~L³); it shrinks the pocket for 4.8 % of the target
training set and is applied identically to every arm.

**Seed.** Every row of the main table uses `TRAIN_SEED=2027`, a single seed, as the
paper states. `scripts/train/train_seeded.py` fixes the seed before Lightning, the
dataloaders and the featuriser touch any random state; in particular it seeds the
implicit `np.random.default_rng()` call inside training featurisation, which is
otherwise unseeded. Additional seeds (2029, 2718, …) appear in the appendix's
multi-seed analysis.

## Where RPR lives in the code

| Paper | Code |
|---|---|
| ℓᵢᵖᵗ(θ), Eq. 1 | `affinity_pointwise()` in `boltz2_rpr/src/boltz/model/loss/affinity.py` |
| eᵢ(θ) = [ℓᵢᵖᵗ(θ) − ℓᵢᵖᵗ(θ₀) − ε]₊, Eq. 4 | `excess` in `OnlineGroupDRO.step_samples`, `loss/group_dro.py` |
| ℓᵢᵖᵗ(θ₀) | `theta0_loss`, the cache from DATA.md step 80 |
| source loss L_S^RPR, Eq. 5 | return value of `step_samples`, plus the unreweighted pairwise term |
| EMA of the family excess, Eq. 6 | `self.ema`, decay `ema_decay` = ρ |
| family-weight update, Eq. 7 | `self.logq[hit] += eta * ema[hit]`, renormalised with `logsumexp` |
| G, q | `self.n`, `self.q` |

Four implementation facts worth knowing before you modify it:

- **q lives in log space.** At η = 1 the multiplicative form overflows after a few
  hundred updates of a single family.
- **`step_samples` must be called on every step on every rank**, with `k = 0` on target
  batches: the per-family excess sums and counts are all-reduced so that every rank
  holds the same q. Skipping the call on one rank desynchronises the collective and the
  job hangs.
- **Only observed families are updated.** One step touches at most `batch_size` of the
  G = 248 families, which is why the weights follow an EMA of each family's excess
  rather than its instantaneous value.
- **Family index 0 is reserved for the target stream**; source families are
  `1 + family_index`. `group_dro` clamps the index to [0, n−1], so passing a stale
  `dro_n_source_groups` raises no error and silently folds several families onto one
  weight. The `fam50` arms read the group count from their prep artifact for this
  reason.

## Cost

One arm: 4 × A100-80GB for ~20 h (7,760 optimiser steps). The eight rows of the main
table are ~640 GPU-hours, excluding the embedding pass of DATA.md step 60.
