"""Metrics for one model on one evaluation set.

The headline ranking metric is AUC: EF saturates at 1/active_rate, so at the active
rates of these test sets the depth-dependent EF numbers compress, while AUC does not
depend on a cutoff depth.  EF is still reported at 0.5 / 1 / 5 percent because the
Boltz-2 paper reports those depths.

Labels are log10(IC50 in uM), so SMALLER is stronger binding: actives are label < 0
(sub-micromolar) and every ranking metric ranks ascending.  Censored values (a '>'
qualifier in the manifest) are lower bounds: they keep their place in the ranking
metrics and are dropped from RMSE.  (Note: `metrics()` only drops them when it is given
a `censored` mask.  The published tables call it without one, i.e. with RMSE over all
labelled records -- matching the appendix statement that "RMSE includes all labeled
records"; the censoring-aware variant is the separate appendix table.)

Families come from fam/fam_cluster.tsv (rep, member) where a member id is T/S plus the
index into fam/seqs.json's tgt/src sequence list; the rep is the family name.  They are
the resampling unit for the paired bootstrap and the strata for the source split into
recallable / non-recallable families.

usage: score.py <preds.json> [--tag NAME] [--stream target|source|pb_PpI_ba|pb_nc_PpI_ba]
                [--baseline preds_theta0.json] [--boot 2000] [--data-root DIR]

The data root defaults to $RPR_DATA.  Files read under it:
    fam/fam_cluster.tsv, fam/seqs.json
    manifest_target_v7.json, manifest_source_v7.json      (heavy-atom strata)
    train_family_map_source_v7.json                       (source recall strata)
    pepbench/<subset>/prot_fasta.csv, pepbench/<subset>/pep_smiles.csv
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import pearsonr, spearmanr

# Resolved from --data-root / $RPR_DATA by main(); every reader goes through data_path()
# so that no absolute path is baked into this module.
DATA_ROOT = os.environ.get("RPR_DATA")


def set_data_root(root: str) -> None:
    global DATA_ROOT
    if not root:
        raise SystemExit("set RPR_DATA or pass --data-root: the released data tree")
    DATA_ROOT = os.path.abspath(os.path.expanduser(root))


def data_path(*parts: str) -> str:
    if not DATA_ROOT:
        raise SystemExit("set RPR_DATA or pass --data-root: the released data tree")
    return os.path.join(DATA_ROOT, *parts)


def pepbench_groups(stream: str) -> tuple[dict, dict]:
    """record id -> (protein sequence, ligand heavy-atom count), for pepbench grouping.

    The proteins of the external benchmarks barely overlap the v7 training set (only
    15.5% of PpI_ba and 6.8% of nc-PpI_ba land inside a v7 MMseqs family), so reusing
    the v7 families would drop the vast majority of records into a single "unknown
    family" bucket and the bootstrap's resampling unit would be meaningless.  The
    external sets therefore use the **protein sequence** as the resampling unit, and the
    paper states that difference.  Record ids correspond one-to-one with CSV row numbers
    (the naming rule of prep_pepbench.py).
    """
    import csv
    import hashlib
    sub = {"pb_PpI_ba": "PpI_ba", "pb_nc_PpI_ba": "nc-PpI_ba"}[stream]
    rid = sub.replace("-", "_")
    with open(data_path("pepbench", sub, "prot_fasta.csv")) as f:
        prot = [r["feature"] for r in csv.DictReader(f)]
    with open(data_path("pepbench", sub, "pep_smiles.csv")) as f:
        smi = [r["feature"] for r in csv.DictReader(f)]
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    fam, heavy = {}, {}
    for i, (p, sm) in enumerate(zip(prot, smi)):
        name = f"{rid}_{i:05d}"
        # Stable hash: Python's str hash is randomly salted and is therefore not
        # consistent across processes, which would make the group ids irreproducible.
        fam[name] = "prot:" + hashlib.md5(p.encode()).hexdigest()[:12]
        m = Chem.MolFromSmiles(sm)
        heavy[name] = m.GetNumAtoms() if m else 0
    return fam, heavy


def family_of_records(stream: str) -> dict:
    """record id -> family name, via the record's protein sequence."""
    rep = {}
    for line in open(data_path("fam", "fam_cluster.tsv")):
        r, m = line.split()
        rep[m] = r
    seqs = json.load(open(data_path("fam", "seqs.json")))
    tag, key, seqk = ("T", "tgt", "protein_seq") if stream == "target" else ("S", "src", "seq")
    fam_of_seq = {seqs[key][int(m[1:])]: r for m, r in rep.items() if m[0] == tag}
    man = json.load(open(data_path(f"manifest_{stream}_v7.json")))
    items = man.items() if isinstance(man, dict) else [(r["id"], r) for r in man]
    return {n: fam_of_seq.get(r[seqk]) for n, r in items}


def metrics(y: np.ndarray, p: np.ndarray, censored: np.ndarray = None) -> dict:
    """y, p: label and prediction in log10(uM); lower = stronger."""
    out = {"n": len(y)}
    out["spearman"] = float(spearmanr(p, y).correlation)
    out["pearson"] = float(pearsonr(p, y)[0])
    keep = ~censored if censored is not None else np.ones(len(y), bool)
    out["rmse"] = float(np.sqrt(np.mean((y[keep] - p[keep]) ** 2))) if keep.any() else float("nan")
    act = y < 0.0                                   # sub-micromolar = active
    out["active_rate"] = float(act.mean())
    if 0 < act.sum() < len(y):
        # AUC of ranking actives ahead of inactives, ascending prediction
        order = np.argsort(p)
        ranks = np.empty(len(p), float)
        ranks[order] = np.arange(1, len(p) + 1)
        n1, n0 = int(act.sum()), int((~act).sum())
        auc = (ranks[~act].sum() - n0 * (n0 + 1) / 2) / (n1 * n0)
        out["auc"] = float(auc)
        for frac in (0.005, 0.01, 0.05):
            k = max(1, int(round(frac * len(y))))
            top = np.argsort(p)[:k]
            out[f"ef{frac:g}"] = float((act[top].sum() / k) / act.mean())
    else:
        out["auc"] = float("nan")
    return out


def boot_diff(y, p, q, fams, n_boot, seed=0):
    """Paired bootstrap over families: AUC(p) - AUC(q), 95% CI."""
    rng = np.random.default_rng(seed)
    uf = sorted(set(fams))
    idx_by_fam = {f: np.where(fams == f)[0] for f in uf}
    d = []
    for _ in range(n_boot):
        pick = rng.choice(len(uf), len(uf), replace=True)
        idx = np.concatenate([idx_by_fam[uf[i]] for i in pick])
        if (y[idx] < 0).sum() in (0, len(idx)):
            continue
        d.append(metrics(y[idx], p[idx])["auc"] - metrics(y[idx], q[idx])["auc"])
    d = np.array(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("preds")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--stream", default="target",
                    choices=["target", "source", "pb_PpI_ba", "pb_nc_PpI_ba"])
    ap.add_argument("--baseline", default=None, help="preds.json to compare against")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--data-root", default=os.environ.get("RPR_DATA"),
                    help="released data tree (default: $RPR_DATA)")
    a = ap.parse_args()
    set_data_root(a.data_root)

    preds = json.load(open(a.preds))
    names = sorted(n for n, v in preds.items() if v.get("label") is not None)
    y = np.array([preds[n]["label"] for n in names], float)
    p = np.array([preds[n]["pred"] for n in names], float)
    pb_heavy = None
    if a.stream.startswith("pb_"):
        fam_map, pb_heavy = pepbench_groups(a.stream)
    else:
        fam_map = family_of_records(a.stream)
    fams = np.array([fam_map.get(n) or "?" for n in names])
    tag = a.tag or a.preds.split("/")[-1]
    print(f"### {tag}  ({a.stream}, n={len(names)}, {len(set(fams))} families)")
    hdr = (f"{'stratum':22s} {'n':>5s} {'Spear':>7s} {'Pear':>7s} {'RMSE':>7s} {'AUC':>7s} "
           f"{'EF0.5%':>7s} {'EF1%':>7s} {'EF5%':>7s}")
    print(hdr)

    def row(label, mask):
        if mask.sum() < 10:
            return
        m = metrics(y[mask], p[mask])
        print(f"{label:22s} {m['n']:5d} {m['spearman']:7.3f} {m['pearson']:7.3f} {m['rmse']:7.3f} "
              f"{m['auc']:7.3f} {m.get('ef0.005', float('nan')):7.2f} {m.get('ef0.01', float('nan')):7.2f} "
              f"{m.get('ef0.05', float('nan')):7.2f}")

    row("ALL", np.ones(len(names), bool))
    if pb_heavy is not None:
        hv = np.array([pb_heavy.get(n, 0) for n in names], float)
        row("ligand heavy <60", hv < 60)
        row("ligand heavy 60-90", (hv >= 60) & (hv < 90))
        row("ligand heavy >=90", hv >= 90)
    elif a.stream == "source":
        # The pre-registered "recallable vs non-recallable families" stratification is
        # always empty under the v7 split: the replay pool is sampled per record, but at
        # the family level it covers all 248 source families, so no source_test record
        # falls outside the pool.  The stratum is printed only when it is non-empty;
        # otherwise fall back to the same heavy-atom stratification as the target, which
        # makes the two internal test sets directly comparable.
        src_fams = set(json.load(open(data_path("train_family_map_source_v7.json"))).values())
        rec = np.array([f in src_fams for f in fams])
        if (~rec).sum() >= 10:
            row("recallable families", rec)
            row("non-recallable families", ~rec)
        else:
            man = json.load(open(data_path("manifest_source_v7.json")))
            items = list(man.items()) if isinstance(man, dict) else [(r["id"], r) for r in man]
            # The source manifest stores heavy_atoms; the target manifest stores
            # n_heavy(_std) -- the field names differ between the two streams.
            hv_of = {n: (r.get("heavy_atoms") or 0) for n, r in items}
            hv = np.array([hv_of.get(n, 0) for n in names], float)
            if (hv > 0).sum() >= 10:
                # The source stream is small molecules / short peptides (median around 28
                # heavy atoms), the target is macrocyclic peptides (median around 84).
                # Applying the target's 60/90 cutoffs would squeeze over ninety percent
                # of the source into the lowest bin, so the source is cut at its own
                # terciles instead.
                lo, hi = np.percentile(hv[hv > 0], [33, 67])
                row(f"heavy atoms <{lo:.0f}", hv < lo)
                row(f"heavy atoms {lo:.0f}-{hi:.0f}", (hv >= lo) & (hv < hi))
                row(f"heavy atoms >={hi:.0f}", hv >= hi)
            else:
                print("  (no heavy-atom field in the source manifest; strata skipped)")
    else:
        heavy = json.load(open(data_path("manifest_target_v7.json")))
        hv = np.array([(heavy[n].get("n_heavy_std") or heavy[n]["n_heavy"]) if n in heavy else 0
                       for n in names], float)
        row("heavy atoms <60", hv < 60)
        row("heavy atoms 60-90", (hv >= 60) & (hv < 90))
        row("heavy atoms >=90", hv >= 90)

    if a.baseline:
        base = json.load(open(a.baseline))
        common = [n for n in names if n in base]
        yb = np.array([preds[n]["label"] for n in common], float)
        pp = np.array([preds[n]["pred"] for n in common], float)
        qb = np.array([base[n]["pred"] for n in common], float)
        fb = np.array([fam_map.get(n) or "?" for n in common])
        d, lo, hi = boot_diff(yb, pp, qb, fb, a.boot)
        sig = "significant" if (lo > 0 or hi < 0) else "not significant (interval spans zero)"
        print(f"\nAUC difference vs {a.baseline.split('/')[-1]} (n={len(common)}, "
              f"family-paired bootstrap x{a.boot}): "
              f"{d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  {sig}")


if __name__ == "__main__":
    sys.exit(main())
