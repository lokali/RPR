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
| L²-SP | λ Σᵢ (θᵢ − θ₀ᵢ)² | [`param_anchor.py`](../boltz2_rpr/src/boltz/model/loss/param_anchor.py) | `target_v8on` | `train.sh l2sp` |
| EWC | λ Σᵢ Fᵢ (θᵢ − θ₀ᵢ)² | [`param_anchor.py`](../boltz2_rpr/src/boltz/model/loss/param_anchor.py) + [`fisher.py`](../boltz2_rpr/src/boltz/model/loss/fisher.py) | `target_v8on` | `train.sh ewc` |
| OD | λ ‖f_θ(x) − f_θ₀(x)‖² on source batches | [`distill.py`](../boltz2_rpr/src/boltz/model/loss/distill.py) | `replay_v8on` | `train.sh od` |
| UR | the labelled source loss, source:target = 1:1 | the sampler itself (no extra term) | `replay_v8on` | `train.sh ur` |
| A-GEM | gradient projection against a source memory | [`agem.py`](../boltz2_rpr/src/boltz/model/loss/agem.py) | `replay_v8on` | `train.sh agem` |
| **RPR (ours)** | reference-relative excess, reweighted per family | [`group_dro.py`](../boltz2_rpr/src/boltz/model/loss/group_dro.py) | `replay_dro_v8on` | `train.sh rpr` |

All of them enter training through one place,
[`boltz2.py`](../boltz2_rpr/src/boltz/model/models/boltz2.py) — anchors at line 1312,
distillation at 943, A-GEM at 1136, RPR at 141 — so the arms can be read side by side.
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

## Reproducing a baseline row

```bash
export RPR_DATA=/path/to/data-root BOLTZ_HOME=$HOME/.boltz
export RPR_RUNS=/path/to/runs RPR_EVAL=/path/to/eval
export RPR_OUT=$RPR_RUNS/ewc_seed2027

TRAIN_SEED=2027 scripts/train/train.sh ewc      # 4 GPUs, 10 epochs, ~20 h on A100-80GB
scripts/eval/pipeline.sh                        # select a checkpoint, score, tabulate
```

Or skip the training and predict with the released head for that row —
`ewc.ckpt` on <https://huggingface.co/LokaLi/RPR-checkpoints>. See
[Route 1 in the main README](../README.md#route-1--evaluate-our-checkpoints-yourself-gpu-no-training).

Matched-budget note: the replay rows (OD, UR, A-GEM, RPR) draw twice as many batches per
epoch as the target-only rows (FT, L²-SP, EWC), half of them source, so that **every row
takes the same number of target gradient steps**. That is what `EQTGT` controls in
`train.sh`; it defaults to the setting the paper used.
