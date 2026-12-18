# Evaluation

The operational guide lives next to the code it describes:
**[`../scripts/eval/README.md`](../scripts/eval/README.md)** — the four stages, the
environment variables, and how to reproduce each row of the main table including the
pretrained one. This page records the protocol and the two conventions behind the
numbers.

## Protocol IV, the only selection rule used

Every reported result uses one checkpoint-selection protocol, applied unchanged to
every test set:

1. Train for all 10 epochs; early stopping is disabled.
2. Predict **every retained checkpoint** on the **complete** target validation set
   (2,064 records) with pocket augmentation **disabled**.
3. Select, per run, the checkpoint with the highest **median within-family Spearman
   correlation**, over families with at least ten labelled records and a defined
   correlation.
4. Use that one checkpoint, unchanged, on all four test sets.

The pretrained Boltz-2 row needs no adaptation and no selection.

**Why not the in-training validation signal.** Lightning's validation during training
runs on 200 batches with random pocket augmentation. That signal is noisy enough that in
an earlier round it selected the wrong checkpoint for 10 of 11 arms, and because early
stopping watches it, it also stopped different methods anywhere between epoch 4 and 5.5
— entangling the training budget with the method identity. Both are off here.

**Why a per-family median rather than a pooled correlation.** Pooled metrics vary by up
to 4.5× across resplits of this corpus, because the protein side is severely long-tailed
(the largest single protein contributes 795 pairs, and 32 % of proteins contribute
exactly one). The within-family median is stable under the same resplits, so it is both
the selection criterion and a reported metric — the same statistic in both roles.

## Two conventions worth knowing before you compare numbers

**RMSE includes every labelled record, censored ones included.** 23 % of target test
labels are bounds (`>` or `<`) and are treated as exact values in the main table;
`score.py` carries a `censored` mask but no caller passes one, which matches what the
appendix states. The appendix's Table 12 gives exact-label and censoring-aware variants.

**AUC.** `score.py` computes AUC from plain `argsort` ranks without tie averaging, which
is the formula in the original scoring module. The published table was produced by the
evaluation driver, which overwrites that field with `sklearn.roc_auc_score(y < 0, -p)`;
`make_main_table.py` therefore uses the sklearn form, with the rank formula as a
fallback when scikit-learn is absent. The two differ only where predictions tie.
Labels are log₁₀(IC₅₀/µM), so **smaller is stronger**: actives are `label < 0` and every
ranking metric ranks ascending.

**External benchmarks use protein sequence, not family, as the bootstrap unit.** Only
15.5 % of PpI_ba and 6.8 % of nc-PpI_ba proteins fall into any of our MMseqs2 families,
so family-based resampling would put nearly every record in one "unknown family" bucket
and the resampling unit would be meaningless.

## Verifying a reproduction

```bash
python scripts/eval/make_main_table.py --pred-dir $RPR_EVAL/test --check
```

`--check` compares the regenerated table against the published values of Table 3 cell by
cell and reports any disagreement. On our own prediction files it reproduces all 8 × 13
cells exactly.

### Without training anything

Those prediction files are part of the data release, so the check above runs on a laptop.
They are stored the way the runs produced them — every predicted step of every run, under
`eval/<run>/<set>/s<step>.json`, with `eval/<run>/selection.json` recording what protocol
IV chose — rather than in the flat layout `make_main_table.py` reads. One script bridges
the two:

```bash
python scripts/eval/link_released_preds.py --release $RPR_DATA/eval --out /tmp/preds
RPR_DATA=... python scripts/eval/make_main_table.py --pred-dir /tmp/preds --check
```

`--step N` pins a different checkpoint for every row instead of honouring
`selection.json`, which is the cheapest way to see how much the selection rule is worth:
the steps the rule rejects cost RPR most of its margin.

### Predicting with a released checkpoint

The checkpoints on the Hub are affinity heads only — the frozen trunk was stripped,
taking each file from 4.25 GB to 70 MB — so they cannot be loaded on their own.
`predict.py` detects this (a `state_dict` of nothing but `affinity*` tensors), loads
`$BOLTZ_HOME/boltz2_aff.ckpt` first and overlays the head, refusing to continue on an
unexpected key or a missing affinity tensor. Nothing special is needed on the command
line:

```bash
scripts/eval/predict.sh target_test_v8 /tmp/rpr_test.json /path/to/rpr.ckpt
```

A checkpoint written by `scripts/train/train.sh` is complete and loads strictly, as
before.

### Re-predicting does not give bit-identical numbers, and what that costs

Two prediction runs of the *same* checkpoint over the *same* records used to disagree by
**mean 0.009, max 0.040** per record, on predictions spanning [−0.9, 0.8] — measured over
four runs, including pairs that differed in nothing but their process id. Stripping the
trunk out of a checkpoint contributes nothing to this: the released `rpr.ckpt` and the
original `last.ckpt` hold bit-identical affinity tensors, and predictions from the two
differed no more than two runs of either did.

The forward pass is not the cause — three calls on one batch agree to eight decimals.
Exactly one of the 67 tensor features differs between two fetches of the same record:
**`ref_pos`**, the reference conformer, by up to 9 Å. The featuriser picks a conformer
with the generator the data module passes in (unseeded `np.random.default_rng()`), and
then `center_random_augmentation()` applies a random roto-translation to it drawn from
**torch's global generator**, which nothing seeds. The rotation is what moves the
prediction.

What that does to the table, measured by perturbing the released predictions with noise
of the same size (20 draws, σ = 0.012):

| metric | shift |
|---|---|
| ρ, r, RMSE, AUC | ≤ 0.001 — below the `--check` tolerance |
| **Fam. ρ** | **up to 0.052** (source), 0.008 (target) |

The pooled metrics are safe; the per-family median is not, because it is a median over
families of ten to a few dozen records, and reordering a handful of them moves it. So a
re-predicted RPR row can read Fam. ρ ≈ 0.47 where the paper reports 0.485, without
anything being wrong.

`predict.sh` therefore sets `RPR_FEATS_SEED=43`, and the data module pins **both**
generators per record from it. Two independent prediction runs then agree on all 40 of 40
records exactly, to the last bit, which is what we verified before writing this down.
Training leaves the variable unset and is unaffected.

Measured for real, rather than simulated, on the full target test set: re-predicting the
released `rpr.ckpt` over all 2,379 records with `RPR_FEATS_SEED=43` moved each prediction
by **mean 0.0095, max 0.122** against the released JSON (no record landed on the same
value), and moved the RPR row of Table 3 in **one** of its thirteen columns — target
Fam. ρ read 0.252 where the paper reports 0.255. The other twelve, source and external
included, came out digit for digit identical, so `make_main_table.py --check` reports a
single `MISMATCH` line on that one cell. That is the expected outcome of re-predicting,
not a sign that something is broken.

**The prediction JSONs in the data release predate this.** They came from the unseeded
path, so predictions regenerated with the flag will not match them digit for digit; they
will match each other, which is what reproduction needs going forward. Unset
`RPR_FEATS_SEED` to get the old behaviour.
