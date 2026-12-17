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
