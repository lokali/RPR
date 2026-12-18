# Baselines — all implemented by us

Adapting a *molecular foundation model* to a new chemical modality while retaining its
original capability is, as far as we know, not yet an established line of work: there is
no body of literature on continual or transfer learning for affinity prediction that we
could compare against directly, and none of the methods below ships with an
implementation for this setting.

**So we implemented all of them ourselves**, inside the same Boltz-2 fork, sharing the
same data streams, the same frozen trunk, the same optimizer, the same number of target
gradient steps and the same checkpoint-selection protocol as our method. The only thing
that differs between the rows of Table 3 is the objective. Everything in this directory
is a pointer into that code — nothing here is a reimplementation of someone else's
release, and nothing is a wrapper around an external package.

## The seven arms of Table 3

Every method trains **only the two affinity heads** (8.74 M parameters, 520 tensors);
the structural trunk and the confidence module (5,019 tensors, 521 M parameters) stay
frozen throughout.

| Table 3 row | What it adds to the target loss | Our implementation | Data config | Train it with |
|---|---|---|---|---|
| Pretrained Boltz-2 | — (no training at all) | — | — | — |
| FT | — (plain fine-tuning on macrocycles) | — | `target_v8on` | `train.sh ft` |
| L²-SP | λ Σᵢ (θᵢ − θ₀ᵢ)² | [`param_anchor.py`](param_anchor.py) | `target_v8on` | `train.sh l2sp` |
| EWC | λ Σᵢ Fᵢ (θᵢ − θ₀ᵢ)² | [`param_anchor.py`](param_anchor.py) + [`fisher.py`](fisher.py) | `target_v8on` | `train.sh ewc` |
| OD | λ ‖f_θ(x) − f_θ₀(x)‖² on source batches | [`distill.py`](distill.py) | `replay_v8on` | `train.sh od` |
| UR | the labelled source loss, source:target = 1:1 | the sampler itself (no extra term) | `replay_v8on` | `train.sh ur` |
| A-GEM | gradient projection against a source memory | [`agem.py`](agem.py) | `replay_v8on` | `train.sh agem` |
| **RPR (ours)** | reference-relative excess, reweighted per family | [`group_dro.py`](group_dro.py) | `replay_dro_v8on` | `train.sh rpr` |

Every module in this directory is plain PyTorch with no Boltz-specific imports, so the
algorithms can be read — and reused — on their own. The fork picks them up through
re-export shims at `boltz2_rpr/src/boltz/model/loss/<name>.py`, so `boltz` keeps importing
them by its own module path; all of them then enter training in one place,
[`boltz2.py`](../boltz2_rpr/src/boltz/model/models/boltz2.py) — anchors at line 1312,
distillation at 943, A-GEM at 1136, RPR at 141 — where the arms can be read side by side.
The data configs are in
[`config_aff/data/`](../boltz2_rpr/scripts/train/config_aff/data/), and the exact hydra
overrides each row uses are the `case` block of
[`scripts/train/train.sh`](../scripts/train/train.sh).

## What each one does, and how we instantiated it

### FT — plain fine-tuning
The reference point: the target stream only, no source information of any kind. It shows
how much small-molecule capability is lost when nothing protects it.

### L²-SP — anchoring to the starting point
*Li et al., "Explicit Inductive Bias for Transfer Learning with Convolutional Networks",
ICML 2018.* A quadratic pull back toward θ₀, the pretrained affinity head. We snapshot θ₀
lazily at the first training forward — **after** the checkpoint weights are loaded, which
matters: anchoring to a randomly initialised head would regularise toward noise. Only
trainable parameters are anchored, so the frozen trunk contributes nothing to the
penalty. **λ = 1.**

### EWC — anchoring, weighted by a Fisher diagonal
*Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks", PNAS 2017.*
The same penalty with per-parameter weights Fᵢ. Two honest notes about our instantiation:

- Without a Fisher, EWC *is* L²-SP (Fᵢ = 1). We therefore compute a real diagonal Fisher
  rather than leaving it unset, and `anchor_reg=ewc` raises if no `fisher_path` is given.
- The Fisher is defined on the source task's own data, which was never released. We
  estimate it on the **reconstructed proxy** and label it as such. It captures which
  parameters the proxy's small-molecule affinities depend on, not the original
  pretraining distribution.

The affinity head is a Gaussian regressor, so the per-sample score is the gradient of the
squared error; we accumulate E[(∂ log p/∂θ)²] over source-train batches and **normalise
the diagonal to mean 1**, so that λ keeps the meaning it has in L²-SP and the two rows are
comparable. **λ = 2.** Build the cache once with
[`scripts/data/85_estimate_fisher.py`](../scripts/data/85_estimate_fisher.py) (one GPU,
3–4 h); `train.sh ewc` refuses to start without it.

### OD — output distillation (Learning without Forgetting)
*Li & Hoiem, "Learning without Forgetting", TPAMI 2017.* A frozen deep copy of the
affinity module becomes the teacher, snapshotted lazily after the weights load. On source
batches the student's affinity prediction is pulled toward the teacher's output by an
MSE term, so source *behaviour* is preserved without source *labels*. The term fires only
on records with `group_id != 0`, i.e. never on macrocycles. Boltz-2's affinity head is an
ensemble of two modules, and we distil both. **λ = 1**, source:target = 1:1.

### UR — uniform replay
*Chaudhry et al., "On Tiny Episodic Memories in Continual Learning", 2019.* The simplest
rehearsal: interleave labelled source assays with target assays and optimise the ordinary
loss on both. There is no extra loss term — the method lives entirely in the sampler, so
the `ur` row and the `rpr` row see the same records in the same proportion and differ
only in how those records are weighted. **source:target = 1:1.**

### A-GEM — averaged gradient episodic memory
*Chaudhry et al., "Efficient Lifelong Learning with A-GEM", ICLR 2019.* An episodic memory
of source batches. Before each optimizer step the current gradient g is tested against a
reference gradient g_ref from a memory batch; if they conflict, g is projected,

    g̃ = g − (⟨g, g_ref⟩ / ⟨g_ref, g_ref⟩) · g_ref

so the update cannot increase the source loss. We store detached CPU copies so the memory
does not hold GPU memory hostage. **Memory of 32 source batches.**

`agem.py` also contains `GroupAGEMMemory`, a per-family variant we wrote while exploring
the idea; **it is not used by any row of Table 3** — `train.sh agem` builds the vanilla
`AGEMMemory`. It is kept because the file is released as written.

### RPR — ours
Described in [the main README](../README.md#how-rpr-works) and in
[`docs/TRAINING.md`](../docs/TRAINING.md), with a line-by-line map from the paper's
Eqs. 6–11 to `group_dro.py`.

## Running them — two ways for every method

Every row of Table 3 can be reproduced either from our released checkpoint, which needs
one GPU and no training, or from scratch. Both need the same environment:

```bash
conda activate boltz-rpr
export RPR_DATA=/path/to/data-root        # built by scripts/data/95_assemble_data_root.py
export BOLTZ_HOME=$HOME/.boltz            # must hold boltz2_aff.ckpt and mols/
export RPR_RUNS=/path/to/runs             # one subdirectory per run
export RPR_EVAL=/path/to/eval             # predictions, selection, the table
hf download LokaLi/RPR-checkpoints --local-dir /path/to/ckpt     # route A only
```

Below, **(A)** is "use our checkpoint" and **(B)** is "train it yourself" (4 GPUs,
10 epochs, ~20 h on A100-80GB each). `target_test_v8` can be swapped for `source_test`,
`pb_PpI_ba` or `pb_nc_PpI_ba`.

### Pretrained Boltz-2 (no fine-tuning)

```bash
# (A) only -- this row is the released model, so there is nothing to train.
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/theta0_target_test_v8.json
```

### FT

```bash
# (A)
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/ft_target_test_v8.json /path/to/ckpt/ft.ckpt
# (B)
RPR_OUT=$RPR_RUNS/ft_seed2027 TRAIN_SEED=2027 scripts/train/train.sh ft
```

### L²-SP

```bash
# (A)
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/l2sp_target_test_v8.json /path/to/ckpt/l2sp.ckpt
# (B)
RPR_OUT=$RPR_RUNS/l2sp_seed2027 TRAIN_SEED=2027 scripts/train/train.sh l2sp
```

### EWC

```bash
# (A)
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/ewc_target_test_v8.json /path/to/ckpt/ewc.ckpt
# (B) needs $RPR_DATA/fisher_v7.pt first -- it ships with the data release, and
#     train.sh refuses to start without it rather than silently running L2-SP.
RPR_OUT=$RPR_RUNS/ewc_seed2027 TRAIN_SEED=2027 scripts/train/train.sh ewc
```

### OD

```bash
# (A)
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/od_target_test_v8.json /path/to/ckpt/od.ckpt
# (B)
RPR_OUT=$RPR_RUNS/od_seed2027 TRAIN_SEED=2027 scripts/train/train.sh od
```

### UR

```bash
# (A)
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/ur_target_test_v8.json /path/to/ckpt/ur.ckpt
# (B)
RPR_OUT=$RPR_RUNS/ur_seed2027 TRAIN_SEED=2027 scripts/train/train.sh ur
```

### A-GEM

```bash
# (A)
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/agem_target_test_v8.json /path/to/ckpt/agem.ckpt
# (B)
RPR_OUT=$RPR_RUNS/agem_seed2027 TRAIN_SEED=2027 scripts/train/train.sh agem
```

### RPR (ours)

```bash
# (A)
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/rpr_target_test_v8.json /path/to/ckpt/rpr.ckpt
# (B)
RPR_OUT=$RPR_RUNS/rpr_seed2027 TRAIN_SEED=2027 scripts/train/train.sh rpr
```

### Assembling Table 3

After route (A) for all eight rows, or after route (B) plus checkpoint selection:

```bash
# route (B) only: select one checkpoint per run by protocol IV, then score the
# four test sets.  Picks up every run under $RPR_RUNS by itself.
scripts/eval/pipeline.sh                  # add LOCAL=1 to run without SLURM

python scripts/eval/make_main_table.py --pred-dir $RPR_EVAL/test --check
```

## What `train.sh <method>` expands to

If you would rather drive hydra yourself — this is the `case` block of
[`train.sh`](../scripts/train/train.sh). All override keys are under
`model.training_args.`.

| `<method>` | data config | overrides it adds |
|---|---|---|
| `ft` | `target_v8on` | *(none)* |
| `l2sp` | `target_v8on` | `anchor_reg=l2sp anchor_lambda=1.0` |
| `ewc` | `target_v8on` | `anchor_reg=ewc anchor_lambda=2.0 fisher_path=$RPR_DATA/fisher_v7.pt` |
| `od` | `replay_v8on` | `distill=true distill_lambda=1.0` |
| `ur` | `replay_v8on` | *(none — replay is the data config)* |
| `agem` | `replay_v8on` | `agem=true agem_mem=32` |
| `rpr` | `replay_dro_v8on` | `group_dro=true dro_lambda=1.0 dro_eps=0.0 dro_ema_decay=0.9 dro_n_source_groups=248 dro_eta=0.4` |

`train.sh` carries its own `#SBATCH` header, so each (B) line can be submitted instead of
run:

```bash
RPR_OUT=$RPR_RUNS/ewc_seed2027 TRAIN_SEED=2027 \
  sbatch -J ewc --export=ALL scripts/train/train.sh ewc
```

## Three things that will otherwise cost you a run

- **Name each run directory `<method>_seed<seed>`.** `pipeline.sh` and
  `make_main_table.py` parse the method out of the directory name to decide which row a
  run belongs to. `ewc_seed2027` works; `my_ewc_run` will not be matched to a row.
- **EWC needs the Fisher first**, as above. To rebuild it rather than download it:
  `scripts/data/85_estimate_fisher.py`, one GPU, 3–4 h.
- **Smoke-test before committing GPU-days.** Two minutes on one GPU, for any method:
  ```bash
  NGPU=1 SPE=20 TRAIN_SEED=2027 RPR_OUT=/tmp/smoke \
  EXTRA_ARGS="+trainer.limit_train_batches=4 ++trainer.limit_val_batches=2" \
    scripts/train/train.sh agem 1
  ```
  Four steps change nothing, but it exercises the configs, the data root, the embeddings
  cache and the objective.

## A note on matched budget

The replay rows (OD, UR, A-GEM, RPR) draw twice as many batches per epoch as the
target-only rows (FT, L²-SP, EWC), half of them source, so that **every row takes the same
number of target gradient steps** — 7,758 target examples per epoch for all seven. That is
what `EQTGT` controls in `train.sh`; it defaults to the setting the paper used.
