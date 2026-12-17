"""Assemble Table 3 (main results) from the per-set prediction JSONs.

Eight rows (the pretrained reference plus seven adaptation methods) x thirteen columns:

    small-molecule source (n=1909):   Fam. rho, rho, r, RMSE, AUC
    macrocycle target    (n=2379):    Fam. rho, rho, r, RMSE, AUC
    external             (n=1533):    PpI_ba rho, nc-PpI_ba rho, All rho

"Fam. rho" is the median Spearman over test families with at least ten labelled records
(36 source and 29 target families); the other per-set metrics pool all labelled test
records.  The external "All" column is the Spearman over the two external sets pooled
into one vector of 1533 records, not the mean of the two per-set correlations.

The external sets have no usable family partition (see score.pepbench_groups), which is
why they contribute rho only.  RMSE here is over all labelled records, censored ones
included -- the censoring-aware variant is a separate appendix table.

usage:
    python make_main_table.py --pred-dir DIR [--seed 2027] [--data-root DIR]
    python make_main_table.py --pred-dir DIR --check          # verify against the paper

Prediction files are looked up, for method key <m> and set <s>, as the first of
    <m>_seed<seed>_<s>.json      (what pipeline.sh writes)
    <m>_<s>.json
and the pretrained row additionally accepts theta0_<s>.json / pretrained_<s>.json.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score import family_of_records, set_data_root  # noqa: E402

SOURCE_SET = "source_test"
TARGET_SET = "target_test_v8"
EXTERNAL_SETS = ("pb_PpI_ba", "pb_nc_PpI_ba")
ALL_SETS = (SOURCE_SET, TARGET_SET) + EXTERNAL_SETS

# Paper row name -> method key used in the prediction file names.  The keys are the
# <method> arguments of scripts/train/train.sh, so a row name maps to the run that
# produced it; "theta0" is the pretrained affinity head, which has no training run.
ROWS = [
    ("Pretrained Boltz-2", "theta0"),
    ("FT", "ft"),
    ("L2-SP", "l2sp"),
    ("EWC", "ewc"),
    ("OD", "od"),
    ("UR", "ur"),
    ("AGEM", "agem"),
    ("RPR", "rpr"),
]
# Aliases accepted in file names, for prediction directories produced by hand.
ALIASES = {
    "theta0": ["theta0", "pretrained"],
    "ft": ["ft", "target"],
    "l2sp": ["l2sp"],
    "ewc": ["ewc"],
    "od": ["od", "distill"],
    "ur": ["ur", "replay"],
    "agem": ["agem"],
    "rpr": ["rpr", "ours"],
}

# (column label, LaTeX label, set, metric, higher-is-better)
COLUMNS = [
    ("Src Fam.rho", r"Fam.\ $\rho\uparrow$", SOURCE_SET, "family_rho", True),
    ("Src rho", r"$\rho\uparrow$", SOURCE_SET, "spearman", True),
    ("Src r", r"$r\uparrow$", SOURCE_SET, "pearson", True),
    ("Src RMSE", r"RMSE$\downarrow$", SOURCE_SET, "rmse", False),
    ("Src AUC", r"AUC$\uparrow$", SOURCE_SET, "auc", True),
    ("Tgt Fam.rho", r"Fam.\ $\rho\uparrow$", TARGET_SET, "family_rho", True),
    ("Tgt rho", r"$\rho\uparrow$", TARGET_SET, "spearman", True),
    ("Tgt r", r"$r\uparrow$", TARGET_SET, "pearson", True),
    ("Tgt RMSE", r"RMSE$\downarrow$", TARGET_SET, "rmse", False),
    ("Tgt AUC", r"AUC$\uparrow$", TARGET_SET, "auc", True),
    ("PpI_ba", r"PpI\_ba", "pb_PpI_ba", "spearman", True),
    ("nc-PpI_ba", r"nc-PpI\_ba", "pb_nc_PpI_ba", "spearman", True),
    ("All", r"All", "external_all", "spearman", True),
]

# Published values, read off Table 3 of the paper (seed 2027, protocol IV selection).
# --check regenerates the table and compares against these.
REFERENCE = {
    "Pretrained Boltz-2": [0.356, 0.455, 0.450, 1.308, 0.738,
                           0.050, 0.283, 0.293, 1.512, 0.625, 0.200, 0.190, 0.157],
    "FT":                 [0.249, 0.467, 0.440, 1.357, 0.723,
                           0.144, 0.237, 0.233, 1.591, 0.613, 0.273, 0.313, 0.300],
    "L2-SP":              [0.261, 0.289, 0.324, 1.527, 0.664,
                           0.151, 0.161, 0.173, 1.684, 0.577, 0.194, 0.232, 0.202],
    "EWC":                [0.340, 0.284, 0.321, 1.523, 0.656,
                           0.219, 0.251, 0.255, 1.653, 0.623, 0.179, 0.219, 0.170],
    "OD":                 [0.359, 0.400, 0.409, 1.365, 0.721,
                           0.165, 0.240, 0.262, 1.526, 0.604, 0.246, 0.286, 0.229],
    "UR":                 [0.307, 0.508, 0.477, 1.335, 0.759,
                           0.114, 0.216, 0.229, 1.559, 0.593, 0.152, 0.261, 0.181],
    "AGEM":               [0.292, 0.534, 0.488, 1.526, 0.768,
                           0.137, 0.149, 0.177, 1.730, 0.558, 0.214, 0.291, 0.237],
    "RPR":                [0.485, 0.611, 0.593, 1.144, 0.814,
                           0.255, 0.312, 0.324, 1.497, 0.640, 0.316, 0.323, 0.317],
}
# Expected record counts, as stated in the table header; a mismatch means the prediction
# file is partial and the row would silently be computed on a subset.
EXPECTED_N = {SOURCE_SET: 1909, TARGET_SET: 2379, "pb_PpI_ba": 1256, "pb_nc_PpI_ba": 277}

LATEX_ROW_LABEL = {
    "Pretrained Boltz-2": r"Pretrained Boltz-2 (no FT)",
    "FT": r"FT~\citep{amini2026boltzft}",
    "L2-SP": r"$L^2$-SP~\citep{li2018explicit}",
    "EWC": r"EWC~\citep{kirkpatrick2017overcoming}",
    "OD": r"OD~\citep{li2016learning}",
    "UR": r"UR~\citep{chaudhry2019tiny}",
    "AGEM": r"AGEM~\citep{chaudhry2019agem}",
    "RPR": r"\method{} (ours)",
}


# --------------------------------------------------------------------------- metrics
def auc_actives_first(p, y) -> float:
    """AUC of ranking actives (label < 0, sub-micromolar) ahead of inactives.

    The published tables used sklearn's roc_auc_score(y < 0, -p), which averages the
    ranks of tied predictions.  score.metrics() uses the plain argsort rank formula,
    which differs by O(ties) -- identical here in practice, since the predictions are
    continuous, but the sklearn form is kept so the numbers reproduce exactly.
    """
    p = np.asarray(p, float)
    act = np.asarray(y, float) < 0.0
    if not (0 < act.sum() < len(act)):
        return float("nan")
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(act, -p))
    except ImportError:
        order = np.argsort(p, kind="stable")
        ranks = np.empty(len(p), float)
        ranks[order] = np.arange(1, len(p) + 1)
        n1, n0 = int(act.sum()), int((~act).sum())
        return float((ranks[~act].sum() - n0 * (n0 + 1) / 2) / (n1 * n0))


def family_rho_median(pred: dict, families: dict, min_n: int = 10) -> float:
    """Median within-family Spearman over families with >= min_n labelled records.

    Families with a constant prediction or a constant label vector have an undefined
    correlation and are dropped (not counted as zero), matching the paper's "families
    need at least ten records and a defined correlation to enter the median".
    """
    groups = collections.defaultdict(list)
    for rid, v in pred.items():
        if families.get(rid) is not None and v.get("label") is not None:
            groups[families[rid]].append((float(v["pred"]), float(v["label"])))
    rhos = []
    for g in sorted(groups):
        if len(groups[g]) < min_n:
            continue
        p, y = np.array(groups[g], float).T
        if np.ptp(p) == 0 or np.ptp(y) == 0:
            continue
        r = float(spearmanr(p, y).statistic)
        if np.isfinite(r):
            rhos.append(r)
    return float(np.median(rhos)) if rhos else float("nan")


def labelled(pred: dict):
    names = sorted(n for n, v in pred.items() if v.get("label") is not None)
    y = np.array([pred[n]["label"] for n in names], float)
    p = np.array([pred[n]["pred"] for n in names], float)
    return names, y, p


def set_metrics(pred: dict, families: dict | None) -> dict:
    _, y, p = labelled(pred)
    out = {
        "n": len(y),
        "spearman": float(spearmanr(p, y).statistic),
        "pearson": float(pearsonr(p, y)[0]),
        # RMSE over all labelled records, censored included (appendix: "RMSE includes
        # all labeled records").
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "auc": auc_actives_first(p, y),
    }
    out["family_rho"] = family_rho_median(pred, families) if families is not None else float("nan")
    return out


# ------------------------------------------------------------------------ file lookup
def find_pred(pred_dir: str, key: str, eval_set: str, seed: str | None) -> str | None:
    for alias in ALIASES[key]:
        cands = []
        if seed:
            cands.append(f"{alias}_seed{seed}_{eval_set}.json")
        cands.append(f"{alias}_{eval_set}.json")
        for c in cands:
            path = os.path.join(pred_dir, c)
            if os.path.exists(path):
                return path
    return None


def collect(pred_dir: str, seed: str | None, strict_n: bool) -> dict:
    """{row name: {column label: value}} for every row whose files are all present."""
    fam = {SOURCE_SET: family_of_records("source"), TARGET_SET: family_of_records("target")}
    table = {}
    for row, key in ROWS:
        per_set, missing = {}, []
        for s in ALL_SETS:
            path = find_pred(pred_dir, key, s, seed)
            if path is None:
                missing.append(s)
                continue
            pred = json.load(open(path))
            n_lab = sum(1 for v in pred.values() if v.get("label") is not None)
            if s in EXPECTED_N and n_lab != EXPECTED_N[s]:
                msg = (f"{row}: {os.path.basename(path)} has {n_lab} labelled records, "
                       f"expected {EXPECTED_N[s]}")
                if strict_n:
                    raise SystemExit("FATAL: " + msg)
                print("WARNING: " + msg, file=sys.stderr)
            per_set[s] = pred
        if missing:
            print(f"skipping row {row!r}: no prediction file for {', '.join(missing)}",
                  file=sys.stderr)
            continue
        mets = {s: set_metrics(per_set[s], fam.get(s)) for s in ALL_SETS}
        # External "All": the two external sets pooled into one vector (n=1533).
        pool_p, pool_y = [], []
        for s in EXTERNAL_SETS:
            _, y, p = labelled(per_set[s])
            pool_y.extend(y.tolist())
            pool_p.extend(p.tolist())
        mets["external_all"] = {"n": len(pool_p),
                                "spearman": float(spearmanr(pool_p, pool_y).statistic)}
        table[row] = {label: mets[s].get(metric, float("nan"))
                      for label, _, s, metric, _ in COLUMNS}
        table[row]["_n"] = {s: mets[s]["n"] for s in ALL_SETS}
        table[row]["_n"]["external_all"] = mets["external_all"]["n"]
    return table


# ------------------------------------------------------------------------- rendering
def best_rows(table: dict) -> dict:
    """{column label: row name} of the best value in each column, over all rows present."""
    best = {}
    for label, _, _, _, higher in COLUMNS:
        vals = [(r, table[r][label]) for r in table if np.isfinite(table[r][label])]
        if not vals:
            continue
        best[label] = max(vals, key=lambda t: t[1] if higher else -t[1])[0]
    return best


def render_markdown(table: dict) -> str:
    heads = [label for label, _, _, _, _ in COLUMNS]
    best = best_rows(table)
    lines = ["| Method | " + " | ".join(heads) + " |",
             "| --- | " + " | ".join(["---:"] * len(heads)) + " |"]
    for row, _ in ROWS:
        if row not in table:
            continue
        cells = []
        for label, _, _, _, _ in COLUMNS:
            v = table[row][label]
            c = "n/a" if not np.isfinite(v) else f"{v:.3f}"
            cells.append(f"**{c}**" if best.get(label) == row else c)
        lines.append(f"| {row} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_latex(table: dict) -> str:
    best = best_rows(table)
    n = table[next(iter(table))]["_n"] if table else {}
    out = [
        r"\begin{tabular}{l ccccc @{\hspace{8pt}} ccccc @{\hspace{8pt}} ccc}",
        r"\toprule",
        (r"& \multicolumn{5}{c}{Small-molecule source ($n=%s$)} "
         r"& \multicolumn{5}{c}{Macrocycle target ($n=%s$)} "
         r"& \multicolumn{3}{c}{External ($n=%s$), $\rho\uparrow$} \\"
         % (n.get(SOURCE_SET, "?"), n.get(TARGET_SET, "?"), n.get("external_all", "?"))),
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}\cmidrule(lr){12-14}",
        "Method & " + " & ".join(tex for _, tex, _, _, _ in COLUMNS) + r" \\",
        r"\midrule",
    ]
    for row, _ in ROWS:
        if row not in table:
            continue
        if row == "RPR":
            out.append(r"\midrule")
        cells = []
        for label, _, _, _, _ in COLUMNS:
            v = table[row][label]
            c = "n/a" if not np.isfinite(v) else f"{v:.3f}"
            cells.append(r"\textbf{%s}" % c if best.get(label) == row else c)
        out.append(f"{LATEX_ROW_LABEL.get(row, row)} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def check(table: dict, tol: float) -> int:
    """Compare the regenerated table against the published Table 3; 0 if it matches."""
    bad = 0
    for row, _ in ROWS:
        if row not in table:
            print(f"CHECK  {row:20s} SKIP (row not regenerated)")
            continue
        ref = REFERENCE[row]
        diffs = []
        for (label, _, _, _, _), r in zip(COLUMNS, ref):
            v = table[row][label]
            if not np.isfinite(v) or abs(v - r) > tol:
                diffs.append(f"{label}={v:.3f} (paper {r:.3f})")
        if diffs:
            bad += 1
            print(f"CHECK  {row:20s} MISMATCH: " + "; ".join(diffs))
        else:
            print(f"CHECK  {row:20s} ok")
    print("CHECK  " + ("all regenerated rows match the published Table 3" if not bad
                       else f"{bad} row(s) differ from the published Table 3"))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred-dir", required=True,
                    help="directory of test-set prediction JSONs (pipeline.sh stage 3)")
    ap.add_argument("--seed", default=None,
                    help="training seed in the file names, e.g. 2027; the paper's main "
                         "table uses 2027")
    ap.add_argument("--data-root", default=os.environ.get("RPR_DATA"),
                    help="released data tree, for the family maps (default: $RPR_DATA)")
    ap.add_argument("--check", action="store_true",
                    help="verify the regenerated table against the published Table 3")
    ap.add_argument("--tol", type=float, default=2e-3,
                    help="absolute tolerance for --check (default 0.002, i.e. the "
                         "rounding of the three printed decimals)")
    ap.add_argument("--json-out", default=None, help="also write the table as JSON")
    ap.add_argument("--allow-partial", action="store_true",
                    help="warn instead of failing when a prediction file is incomplete")
    a = ap.parse_args()
    set_data_root(a.data_root)

    table = collect(a.pred_dir, a.seed, strict_n=not a.allow_partial)
    if not table:
        raise SystemExit(f"no complete row found in {a.pred_dir}")

    print("## Table 3 (markdown)\n")
    print(render_markdown(table))
    print("\n## Table 3 (LaTeX)\n")
    print(render_latex(table))
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump({r: {k: v for k, v in d.items() if not k.startswith("_")}
                       for r, d in table.items()}, f, indent=1)
        print(f"\n[wrote {a.json_out}]")
    if a.check:
        print()
        return check(table, a.tol)
    return 0


if __name__ == "__main__":
    sys.exit(main())
