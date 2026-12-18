# Baselines

Adapting a molecular foundation model to a new chemical modality *while retaining what it
already does well* is not yet an established line of work: there is no body of literature
on continual or transfer learning for affinity prediction that we could compare against
directly, and none of the methods below ships an implementation for this setting. We
implemented every one of them ourselves, in this directory, sharing the same data streams,
the same frozen trunk, the same optimizer and the same number of target gradient steps as
our method — **the only thing that differs between the rows of Table 3 is the objective.**

Every method trains only the two affinity heads (8.74 M parameters, 520 tensors); the
structural trunk and the confidence module (5,019 tensors, 521 M parameters) stay frozen.

| Table 3 row | What it adds to the target loss | Implementation | Checkpoint | `train.sh` |
|---|---|---|---|---|
| Pretrained Boltz-2 | — (no training) | — | *(the released model)* | — |
| FT | — (plain fine-tuning) | — | `ft.ckpt` | `ft` |
| L²-SP | λ Σᵢ (θᵢ − θ₀ᵢ)² | [`param_anchor.py`](param_anchor.py) | `l2sp.ckpt` | `l2sp` |
| EWC | λ Σᵢ Fᵢ (θᵢ − θ₀ᵢ)² | [`param_anchor.py`](param_anchor.py), [`fisher.py`](fisher.py) | `ewc.ckpt` | `ewc` |
| OD | λ ‖f_θ − f_θ₀‖² on source batches | [`distill.py`](distill.py) | `od.ckpt` | `od` |
| UR | the labelled source loss, 1:1 replay | the sampler ([`assay.py`](../boltz2_rpr/src/boltz/data/sample/assay.py)) | `ur.ckpt` | `ur` |
| A-GEM | gradient projection against a source memory | [`agem.py`](agem.py) | `agem.ckpt` | `agem` |
| **RPR (ours)** | reference-relative excess, reweighted per family | [`group_dro.py`](group_dro.py) | `rpr.ckpt` | `rpr` |

Each module here is plain PyTorch with no Boltz-specific imports, so the algorithms can be
read and reused on their own. The fork picks them up through re-export shims at
`boltz2_rpr/src/boltz/model/loss/<name>.py`; all of them then enter training in one place,
[`boltz2.py`](../boltz2_rpr/src/boltz/model/models/boltz2.py), where the arms can be read
side by side.

## Setup

Everything below assumes this, once:

```bash
conda activate boltz-rpr
export RPR_DATA=/path/to/data-root        # built by scripts/data/95_assemble_data_root.py
export BOLTZ_HOME=$HOME/.boltz            # must hold boltz2_aff.ckpt and mols/
export RPR_RUNS=/path/to/runs             # one subdirectory per run
export RPR_EVAL=/path/to/eval             # predictions, selection, the table
hf download LokaLi/RPR-checkpoints --local-dir /path/to/ckpt
```

Every row can be reproduced two ways: **(A)** predict with our released checkpoint — one
GPU, no training — or **(B)** train it yourself: 4 GPUs, 10 epochs, ~20 h on A100-80GB.
`target_test_v8` can be swapped for `source_test`, `pb_PpI_ba` or `pb_nc_PpI_ba`.

---

## Pretrained Boltz-2

The released model, evaluated without any fine-tuning. It is the reference every other row
is measured against, and the θ₀ whose per-record losses RPR caches.

```bash
# (A) only — there is nothing to train.  With no checkpoint argument, predict.sh
#     evaluates $BOLTZ_HOME/boltz2_aff.ckpt.
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/theta0_target_test_v8.json
```

## FT

Plain fine-tuning on the target stream, with no source information of any kind. It shows
how much small-molecule capability is lost when nothing protects it.

```bash
# (A)
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/ft_target_test_v8.json /path/to/ckpt/ft.ckpt
# (B)
RPR_OUT=$RPR_RUNS/ft_seed2027 TRAIN_SEED=2027 scripts/train/train.sh ft
```
<sub>hydra: `data=target_v8on`, no extra loss term.</sub>

## L²-SP

*Li et al., "Explicit Inductive Bias for Transfer Learning with Convolutional Networks",
ICML 2018.* A quadratic pull back toward θ₀, the pretrained affinity head. We snapshot θ₀
lazily at the first training forward — **after** the checkpoint weights are loaded, which
matters: anchoring to a randomly initialised head would regularise toward noise. Only
trainable parameters are anchored, so the frozen trunk contributes nothing. **λ = 1.**

```bash
# (A)
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/l2sp_target_test_v8.json /path/to/ckpt/l2sp.ckpt
# (B)
RPR_OUT=$RPR_RUNS/l2sp_seed2027 TRAIN_SEED=2027 scripts/train/train.sh l2sp
```
<sub>hydra: `data=target_v8on`, `anchor_reg=l2sp anchor_lambda=1.0`.</sub>

## EWC

*Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks", PNAS 2017.*
The same penalty with per-parameter weights Fᵢ. **λ = 2.** Two honest notes:

- Without a Fisher, EWC *is* L²-SP (Fᵢ = 1). We therefore compute a real diagonal Fisher,
  and `anchor_reg=ewc` raises if no `fisher_path` is given.
- The Fisher is defined on the source task's own data, which was never released. We
  estimate it on the **reconstructed proxy** and label it as such: it captures which
  parameters the proxy's small-molecule affinities depend on, not the original pretraining
  distribution.

The affinity head is a Gaussian regressor, so the per-sample score is the gradient of the
squared error; we accumulate E[(∂ log p/∂θ)²] over source-train batches and **normalise the
diagonal to mean 1**, so λ keeps the meaning it has in L²-SP and the two rows stay
comparable.

```bash
# (A)
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/ewc_target_test_v8.json /path/to/ckpt/ewc.ckpt
# (B) needs $RPR_DATA/fisher_v7.pt, which ships with the data release.  train.sh
#     refuses to start without it rather than silently running L2-SP.  To rebuild
#     it: scripts/data/85_estimate_fisher.py, one GPU, 3-4 h.
RPR_OUT=$RPR_RUNS/ewc_seed2027 TRAIN_SEED=2027 scripts/train/train.sh ewc
```
<sub>hydra: `data=target_v8on`, `anchor_reg=ewc anchor_lambda=2.0 fisher_path=$RPR_DATA/fisher_v7.pt`.</sub>

## OD — output distillation

*Li & Hoiem, "Learning without Forgetting", TPAMI 2017.* A frozen deep copy of the affinity
module becomes the teacher, snapshotted lazily after the weights load. On source batches
the student's prediction is pulled toward the teacher's output by an MSE term, so source
*behaviour* is preserved without source *labels*. The term fires only on records with
`group_id != 0`, i.e. never on macrocycles. Boltz-2's affinity head is an ensemble of two
modules and we distil both. **λ = 1**, source:target = 1:1.

```bash
# (A)
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/od_target_test_v8.json /path/to/ckpt/od.ckpt
# (B)
RPR_OUT=$RPR_RUNS/od_seed2027 TRAIN_SEED=2027 scripts/train/train.sh od
```
<sub>hydra: `data=replay_v8on`, `distill=true distill_lambda=1.0`.</sub>

## UR — uniform replay

*Chaudhry et al., "On Tiny Episodic Memories in Continual Learning", 2019.* The simplest
rehearsal: interleave labelled source assays with target assays and optimise the ordinary
loss on both. There is no extra loss term — the method lives entirely in the sampler, so
`ur` and `rpr` see the same records in the same proportion and differ only in how those
records are weighted. **source:target = 1:1.**

```bash
# (A)
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/ur_target_test_v8.json /path/to/ckpt/ur.ckpt
# (B)
RPR_OUT=$RPR_RUNS/ur_seed2027 TRAIN_SEED=2027 scripts/train/train.sh ur
```
<sub>hydra: `data=replay_v8on`, no extra loss term.</sub>

## A-GEM

*Chaudhry et al., "Efficient Lifelong Learning with A-GEM", ICLR 2019.* An episodic memory
of source batches. Before each optimizer step the current gradient g is tested against a
reference gradient g_ref from a memory batch; if they conflict, g is projected,

    g̃ = g − (⟨g, g_ref⟩ / ⟨g_ref, g_ref⟩) · g_ref

so the update cannot increase the source loss. We store detached CPU copies so the memory
does not hold GPU memory hostage. **Memory of 32 source batches.**

`agem.py` also contains `GroupAGEMMemory`, a per-family variant we wrote while exploring
the idea; **it is not used by any row of Table 3** — `train.sh agem` builds the vanilla
`AGEMMemory`. It is kept because the file is released as written.

```bash
# (A)
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/agem_target_test_v8.json /path/to/ckpt/agem.ckpt
# (B)
RPR_OUT=$RPR_RUNS/agem_seed2027 TRAIN_SEED=2027 scripts/train/train.sh agem
```
<sub>hydra: `data=replay_v8on`, `agem=true agem_mem=32`.</sub>

## RPR (ours)

Target supervision plus a reference-relative source penalty: each source record is charged
only its loss increase *above the pretrained model's own loss*, aggregated per protein
family, with the families that are degrading adaptively up-weighted. A line-by-line map
from the paper's Eqs. 6–11 to [`group_dro.py`](group_dro.py) is in
[`docs/TRAINING.md`](../docs/TRAINING.md). **λ = 1, ε = 0, ρ = 0.9, η = 0.4, G = 248.**

```bash
# (A)
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/rpr_target_test_v8.json /path/to/ckpt/rpr.ckpt
# (B)
RPR_OUT=$RPR_RUNS/rpr_seed2027 TRAIN_SEED=2027 scripts/train/train.sh rpr
```
<sub>hydra: `data=replay_dro_v8on`, `group_dro=true dro_lambda=1.0 dro_eps=0.0 dro_ema_decay=0.9 dro_n_source_groups=248 dro_eta=0.4`.</sub>

---

## Assembling Table 3

After route (A) for all eight rows, or after route (B) plus checkpoint selection:

```bash
# route (B) only: predict every retained checkpoint of every run on the clean
# target validation set, pick one per run by protocol IV, score the four test
# sets.  Picks up every run under $RPR_RUNS by itself.
scripts/eval/pipeline.sh                  # add LOCAL=1 to run without SLURM

python scripts/eval/make_main_table.py --pred-dir $RPR_EVAL/test --check
```

## Three things that will otherwise cost you a run

- **Name each run directory `<method>_seed<seed>`.** `pipeline.sh` and
  `make_main_table.py` parse the method out of the directory name to decide which row a
  run belongs to. `ewc_seed2027` works; `my_ewc_run` will not be matched to a row.
- **EWC needs the Fisher first**, as above.
- **Smoke-test before committing GPU-days.** Two minutes on one GPU, for any method:
  ```bash
  NGPU=1 SPE=20 TRAIN_SEED=2027 RPR_OUT=/tmp/smoke \
  EXTRA_ARGS="+trainer.limit_train_batches=4 ++trainer.limit_val_batches=2" \
    scripts/train/train.sh agem 1
  ```
  Four steps change nothing, but it exercises the configs, the data root, the embeddings
  cache and the objective.

On a cluster, each (B) line can be submitted rather than run — `train.sh` carries its own
`#SBATCH` header:

```bash
RPR_OUT=$RPR_RUNS/ewc_seed2027 TRAIN_SEED=2027 \
  sbatch -J ewc --export=ALL scripts/train/train.sh ewc
```

**Matched budget.** The replay rows (OD, UR, A-GEM, RPR) draw twice as many batches per
epoch as the target-only rows (FT, L²-SP, EWC), half of them source, so that every row
takes the same number of target gradient steps — 7,758 target examples per epoch for all
seven. That is what `EQTGT` controls in `train.sh`; it defaults to the setting the paper
used.
