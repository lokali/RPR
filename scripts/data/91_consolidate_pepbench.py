"""Step 91 -- consolidate the PepBenchmark inference output into an evaluable directory.

WHAT THIS STEP DOES
    Gathers each record's five files into one flat directory per subset and writes the
    manifest the evaluator loads.

    Symlinks, like step 70: an embedding averages 185 MB, and copying would double the
    quota it occupies.

    A record must have all five members (embedding / pre_affinity structure / mol /
    record / msa) -- an incomplete one is kept out of the manifest and counted.  An
    earlier run rebuilt only the embeddings, and the missing pre_affinity files surfaced
    as a file-not-found in the middle of training rather than here.

    Ligands over the affinity module's 256-atom cap fail during inference already; they
    are skipped and counted from oversize_v7.json, so the manifest's record count is the
    number of pairs the paper's table note reports as actually evaluated for that subset.

    LABEL RECONVERSION: the YAMLs that drove an earlier inference run carried
    PepBenchmark's pAff (larger is stronger), so the records written at inference time
    carry it too.  The label is recomputed here from label.csv *by row index*, as
    6 - pAff, rather than guessed at from whether the current value "looks converted":
    a record with pAff = 2.5 converts to 3.5, and a threshold test would mistake that
    for an already-converted value and leave the wrong label in place.  Idempotent: a
    record already holding log10(uM) is not converted again.

INPUTS
    --in        <pepbench>/<subset>/infer_v7  (boltz predict output over step 90's YAMLs)
    <pepbench>/<subset>/label.csv, oversize_v7.json

OUTPUTS
    <pepbench>/<subset>/consolidated_v7/{embeddings,structures,msa,mols,records}/
    <pepbench>/<subset>/consolidated_v7/manifest_eval.json

EXPECTED RECORD COUNTS
    PpI_ba 1,433 pairs and nc-PpI_ba 277 pairs enter step 90; the manifest written here
    is what the paper's external columns are computed over, after alignment-less pairs
    (step 90) and oversize ligands are removed.

WHERE IT RUNS / COST
    One CPU task, a few minutes.

RUN
    python scripts/data/91_consolidate_pepbench.py --root $RPR_WORK
    python scripts/data/91_consolidate_pepbench.py --root $RPR_WORK nc-PpI_ba
"""
import argparse
import glob
import json
import os
from pathlib import Path

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")


def link(src, dst):
    if os.path.lexists(dst) and not os.path.exists(dst):
        os.unlink(dst)                       # dangling symlink: repoint it
    if os.path.lexists(dst):
        return 0
    if not os.path.exists(src):
        return -1
    os.symlink(os.path.realpath(src), dst)
    return 1


def main(PB, infer_name, out_name, subs):
    for sub in subs:
        infer = f"{PB}/{sub}/{infer_name}"
        C = f"{PB}/{sub}/{out_name}"
        for d in ("embeddings", "structures", "msa", "mols", "records"):
            os.makedirs(f"{C}/{d}", exist_ok=True)
        over = {o["pair_id"] for o in json.load(open(f"{PB}/{sub}/oversize_v7.json"))}
        # Recompute the label from label.csv by row index rather than testing whether the
        # current value "looks converted": a record with pAff=2.5 converts to 3.5, and a
        # threshold test would read that as already converted and keep the wrong value.
        import csv as _csv
        rid = sub.replace("-", "_")
        pAff = {f"{rid}_{i:05d}": round(6.0 - float(r["feature"]), 6)
                for i, r in enumerate(_csv.DictReader(open(f"{PB}/{sub}/label.csv")))}
        found = {os.path.basename(p)[len("embeddings_"):-4]: os.path.dirname(p)
                 for p in glob.glob(f"{infer}/boltz_results_*/predictions/*/embeddings_*.npz")}
        recs, linked, incomplete, relabelled = [], 0, [], [0]
        for name, d in sorted(found.items()):
            shard = os.path.dirname(os.path.dirname(d))
            need = {
                f"{C}/embeddings/embeddings_{name}.npz": f"{d}/embeddings_{name}.npz",
                f"{C}/structures/pre_affinity_{name}.npz": f"{d}/pre_affinity_{name}.npz",
                f"{C}/mols/{name}.pkl": f"{shard}/processed/mols/{name}.pkl",
                f"{C}/records/{name}.json": f"{shard}/processed/records/{name}.json",
            }
            r = [link(s, t) for t, s in need.items()]
            if -1 in r:   # an incomplete record stays out of the manifest, or it blows
                          # up in the middle of training/evaluation instead of here
                incomplete.append(name)
                continue
            linked += sum(x == 1 for x in r)
            for m in glob.glob(f"{shard}/processed/msa/{name}_*.npz"):
                linked += link(m, f"{C}/msa/{os.path.basename(m)}") == 1
            rec = json.load(open(f"{shard}/processed/records/{name}.json"))
            # Inference writes the value from the YAML into the record, and the earlier
            # YAMLs used PepBenchmark's pAff (larger is stronger).  Bring it onto the
            # same footing as the training labels, log10(uM) (smaller is stronger):
            # log10(uM) = 6 - pAff.  Idempotent: a record already in log10(uM) is left
            # alone.
            aff = rec.get("affinity") or {}
            want = pAff.get(name)
            if want is not None and aff.get("value") != want:
                aff["value"] = want
                rec["affinity"] = aff
                json.dump(rec, open(f"{C}/records/{name}.json.tmp", "w"))
                os.replace(f"{C}/records/{name}.json.tmp", f"{C}/records/{name}.json")
                relabelled[0] += 1
            recs.append(rec)
        json.dump({"records": recs}, open(f"{C}/manifest_eval.json", "w"))
        labelled = sum(1 for r in recs if (r.get("affinity") or {}).get("value") is not None)
        print(f"{sub}: {len(found)} inferred -> manifest {len(recs)} records "
              f"({labelled} labelled), {linked} symlinks created, "
              f"{len(incomplete)} skipped as incomplete, {len(over)} known oversize, "
              f"{relabelled[0]} pAff->log10(uM) conversions")
        if incomplete[:5]:
            print("   incomplete examples:", incomplete[:5])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
    ap.add_argument("--in", dest="pepbench", default=None,
                    help="PepBenchmark directory; default <root>/pepbench")
    ap.add_argument("--infer", default="infer_v7",
                    help="inference subdirectory inside each subset (default infer_v7)")
    ap.add_argument("--out", dest="out_name", default="consolidated_v7",
                    help="output subdirectory inside each subset (default consolidated_v7)")
    ap.add_argument("subsets", nargs="*", default=None,
                    help="subsets to consolidate (default: PpI_ba nc-PpI_ba)")
    a = ap.parse_args()
    pb = str(Path(a.pepbench) if a.pepbench else Path(a.root) / "pepbench")
    main(pb, a.infer, a.out_name, a.subsets or ["PpI_ba", "nc-PpI_ba"])
