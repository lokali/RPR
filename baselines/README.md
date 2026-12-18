# Baselines

The seven trained rows of Table 3, implemented here, one module per objective. Every row
reproduces two ways: **(A)** predict with our released checkpoint — one GPU, no training —
or **(B)** train it yourself, 4 GPUs × 10 epochs, ~20 h on A100-80GB.

| Method | What it adds to the target loss | Implementation |
|---|---|---|
| `ft` | — (plain fine-tuning) | — |
| `l2sp` | λ Σᵢ (θᵢ − θ₀ᵢ)² | [`param_anchor.py`](param_anchor.py) |
| `ewc` | λ Σᵢ Fᵢ (θᵢ − θ₀ᵢ)² | [`param_anchor.py`](param_anchor.py) + [`fisher.py`](fisher.py) |
| `od` | λ ‖f_θ − f_θ₀‖² on source batches | [`distill.py`](distill.py) |
| `ur` | the labelled source loss, 1:1 replay | the sampler, [`assay.py`](../boltz2_rpr/src/boltz/data/sample/assay.py) |
| `agem` | gradient projection against a source memory | [`agem.py`](agem.py) |
| **`rpr`** | reference-relative excess, reweighted per family | [`group_dro.py`](group_dro.py) |

## 1. Set up

```bash
conda activate boltz-rpr
export RPR_DATA=/path/to/data-root        # built by scripts/data/95_assemble_data_root.py
export BOLTZ_HOME=$HOME/.boltz            # must hold boltz2_aff.ckpt and mols/
export RPR_RUNS=/path/to/runs
export RPR_EVAL=/path/to/eval
hf download LokaLi/RPR-checkpoints --local-dir /path/to/ckpt     # route (A)
```

## 2. Run one row

Set `M` to any method above; everything else is identical across rows. `train.sh` resolves
the data config, the extra loss term and its hyperparameters from the name alone.

```bash
M=ewc        # ft | l2sp | ewc | od | ur | agem | rpr

# (A) evaluate our released checkpoint
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/${M}_target_test_v8.json \
    /path/to/ckpt/$M.ckpt

# (B) train it instead
RPR_OUT=$RPR_RUNS/${M}_seed2027 TRAIN_SEED=2027 scripts/train/train.sh $M
```

Swap `target_test_v8` for `source_test`, `pb_PpI_ba` or `pb_nc_PpI_ba` to score the other
test sets. The eighth row, pretrained Boltz-2, is route (A) with no checkpoint argument:

```bash
scripts/eval/predict.sh target_test_v8 $RPR_EVAL/test/theta0_target_test_v8.json
```

On a cluster, submit instead of run — `train.sh` carries its own `#SBATCH` header:

```bash
RPR_OUT=$RPR_RUNS/ewc_seed2027 TRAIN_SEED=2027 \
  sbatch -J ewc --export=ALL scripts/train/train.sh ewc
```

## 3. Assemble Table 3

```bash
# route (B) only: pick one checkpoint per run by protocol IV, score the four test sets
scripts/eval/pipeline.sh                  # add LOCAL=1 to run without SLURM

python scripts/eval/make_main_table.py --pred-dir $RPR_EVAL/test --check
```

### 3.1 Three things that will otherwise cost you a run

- **Name each run directory `<method>_seed<seed>`.** `pipeline.sh` and
  `make_main_table.py` read the method out of the directory name to decide which row a run
  belongs to. `ewc_seed2027` works; `my_ewc_run` will not be matched.
- **EWC needs `$RPR_DATA/fisher_v7.pt` first.** It ships with the data release;
  `train.sh ewc` refuses to start without it rather than silently running L²-SP. To
  rebuild it: `scripts/data/85_estimate_fisher.py`, one GPU, 3–4 h.
- **Smoke-test before committing GPU-days** — two minutes on one GPU, any method:
  ```bash
  NGPU=1 SPE=20 TRAIN_SEED=2027 RPR_OUT=/tmp/smoke \
  EXTRA_ARGS="+trainer.limit_train_batches=4 ++trainer.limit_val_batches=2" \
    scripts/train/train.sh agem 1
  ```

## 4. The algorithms

Every method trains only the two affinity heads (8.74 M parameters); the structural trunk
and the confidence module (521 M) stay frozen. Implementation details and the reasoning
behind each choice are in the module docstrings.

**`ft`** — plain fine-tuning on the target stream, no source information of any kind. The
reference point for how much small-molecule capability is lost when nothing protects it.

**`l2sp`** — a quadratic pull back toward θ₀, the pretrained head, λ = 1
([Li et al., 2018](https://arxiv.org/abs/1802.01483)). θ₀ is snapshotted *after* the
checkpoint loads, so the anchor is the pretrained head and not a random one.

**`ewc`** — the same penalty weighted by a diagonal Fisher, λ = 2
([Kirkpatrick et al., 2017](https://arxiv.org/abs/1612.00796)). The Fisher is estimated on
the proxy and normalised to mean 1 so λ means the same thing as in L²-SP. Without one, EWC
would be exactly L²-SP, so `train.sh` refuses to run without it.

**`od`** — output distillation, λ = 1 ([Li & Hoiem, 2017](https://arxiv.org/abs/1606.09282)).
A frozen copy of the affinity module teaches the student on source batches only, preserving
source *behaviour* without source *labels*. Boltz-2's head is an ensemble of two modules
and we distil both.

**`ur`** — uniform replay, source:target = 1:1
([Chaudhry et al., 2019](https://arxiv.org/abs/1902.10486)). No extra loss term: the method
is the sampler, so `ur` and `rpr` see the same records in the same proportion and differ
only in how those records are weighted.

**`agem`** — averaged gradient episodic memory, 32 source batches
([Chaudhry et al., 2019](https://arxiv.org/abs/1812.00420)). If the step conflicts with a
reference gradient from memory, it is projected so it cannot increase the source loss.
`agem.py` also holds a per-family variant we explored; **no published row uses it.**

**`rpr`** (ours) — target supervision plus a reference-relative source penalty: each source
record is charged only its loss increase *above the pretrained model's own loss*, pooled per
protein family, with degrading families adaptively up-weighted. λ = 1, ε = 0, ρ = 0.9,
η = 0.4, G = 248. Eqs. 6–11 of the paper map line by line onto `group_dro.py`; see
[`docs/TRAINING.md`](../docs/TRAINING.md).

---

## Appendix

<details>
<summary>A1. What each method expands to on the hydra command line</summary>

The `case` block of [`train.sh`](../scripts/train/train.sh). All keys are under
`model.training_args.`

| `M` | data config | overrides |
|---|---|---|
| `ft` | `target_v8on` | *(none)* |
| `l2sp` | `target_v8on` | `anchor_reg=l2sp anchor_lambda=1.0` |
| `ewc` | `target_v8on` | `anchor_reg=ewc anchor_lambda=2.0 fisher_path=$RPR_DATA/fisher_v7.pt` |
| `od` | `replay_v8on` | `distill=true distill_lambda=1.0` |
| `ur` | `replay_v8on` | *(none — replay is the data config)* |
| `agem` | `replay_v8on` | `agem=true agem_mem=32` |
| `rpr` | `replay_dro_v8on` | `group_dro=true dro_lambda=1.0 dro_eps=0.0 dro_ema_decay=0.9 dro_n_source_groups=248 dro_eta=0.4` |

**Matched budget.** The replay rows (`od`, `ur`, `agem`, `rpr`) draw twice as many batches
per epoch as the target-only rows, half of them source, so every row takes the same number
of target gradient steps — 7,758 target examples per epoch for all seven. `EQTGT` controls
this and defaults to the setting the paper used.

</details>

<details>
<summary>A2. Why these are our own implementations</summary>

Adapting a molecular foundation model to a new chemical modality *while retaining what it
already does well* is not yet an established line of work: there is no body of literature
on continual or transfer learning for affinity prediction we could compare against
directly, and none of these methods ships an implementation for this setting. We wrote all
of them, against the same data streams, the same frozen trunk, the same optimizer and the
same number of target gradient steps as our method — so the only thing that differs
between the rows of Table 3 is the objective.

Each module here is plain PyTorch with no Boltz-specific imports, so the algorithms can be
read and reused on their own. The fork picks them up through re-export shims at
`boltz2_rpr/src/boltz/model/loss/<name>.py`; all of them then enter training in one place,
[`boltz2.py`](../boltz2_rpr/src/boltz/model/models/boltz2.py), where the arms can be read
side by side.

</details>
