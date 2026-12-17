"""Step 70 -- collect both streams into one consolidated directory per stream.

WHAT THIS STEP DOES
    Gathers the five files every record needs -- embedding, pre_affinity structure,
    mol pickle, record JSON and the msa npz(s) -- from wherever inference wrote them,
    into one flat directory per stream, and writes the manifest the trainer loads.

    **Symlinks rather than copies**: an embedding averages 185 MB and the same file is
    often reachable from three trees (the v4, v6 and v7 inference runs), since reuse is
    matched on chemistry rather than on names.  Copying would multiply a 7.2 TB corpus
    by the number of trees that can reach it and blow the storage quota; the cost
    figures in the paper follow these links, so shared records are counted once.

    Zero-byte members are repointed at a good copy where one exists: a dead shard writes
    empty records that otherwise shadow the real ones, which is how a single 0-byte file
    stalled an earlier manifest build.

    The record JSON is the one exception to symlinking.  A reused pair was computed under
    a different name, and the record JSON carries that name in `id` and in every chain's
    `msa_id`.  Manifest.load reads the id from the file, so symlinking would hand the
    trainer the old name: the split list would not match it and the family map would miss
    it, silently dropping the record into group 0.  It is rewritten instead.

INPUTS
    manifests (steps 17, 19), v7_reuse_<stream>.json (step 50), the inference trees
    (step 60, plus earlier generations whose embeddings are reused)

OUTPUTS
    <root>/peptide_ft6/v7_consolidated_<stream>/{embeddings,structures,msa,mols,records}/
    <root>/peptide_ft6/v7_consolidated_<stream>/manifest_all.json
    manifest.json -> manifest_all.json (symlink; the trainer looks for manifest.json)

EXPECTED RECORD COUNTS
    target 19,985 and source 19,996 requested; 39,952 complexes have an embedding, so a
    handful are reported as missing.  Storage after linking: 7.2 TB of embeddings,
    27.3 GB of alignments.

WHERE IT RUNS / COST
    One CPU task on a node that can see the Lustre trees; ~1 h, dominated by stat()
    calls over ~200k files.

RUN
    python scripts/data/70_consolidate.py --root $RPR_WORK
"""
import argparse
import json, glob, os
from pathlib import Path

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")
# Relative to --root.  The first two are this pipeline's own; the rest are earlier
# generations whose embeddings are reused by content (see step 50).
DEFAULT_INFER_TREES = [
    "peptide_ft6/v7_infer_t",
    "peptide_ft6/v7_infer_s",
    "peptide_ft4/infer_all",
    "peptide_ft6/infer_all",
    "peptide_ft6/src_infer",
]

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--in", dest="infer_trees", action="append", default=None,
                help="inference output tree, absolute or relative to --root; repeatable")
ap.add_argument("--out", dest="out", default=None,
                help="directory holding the manifests and the consolidated trees; "
                     "default <root>/peptide_ft6")
args = ap.parse_args()

B = str(Path(args.root))
P6 = str(Path(args.out) if args.out else Path(B) / "peptide_ft6")
TREES = [t if os.path.isabs(t) else f"{B}/{t}"
         for t in (args.infer_trees or DEFAULT_INFER_TREES)]

# name -> the tree its prediction directory lives in
pred = {}
for tree in TREES:
    for p in glob.glob(f"{tree}/boltz_results_*/predictions/*/embeddings_*.npz"):
        pred[os.path.basename(p)[len("embeddings_"):-4]] = os.path.dirname(p)

def link(src, dst):
    if os.path.islink(dst) or os.path.exists(dst): return 0
    if not os.path.exists(src): return -1
    os.symlink(os.path.realpath(src), dst); return 1

for stream, mf, seqk in (("target", "manifest_target_v7.json", "protein_seq"),
                         ("source", "manifest_source_v7.json", "seq")):
    man = json.load(open(f"{P6}/{mf}"))
    reuse = json.load(open(f"{P6}/v7_reuse_{stream}.json"))
    C = f"{P6}/v7_consolidated_{stream}"
    for sub in ("embeddings", "structures", "msa", "mols", "records"):
        os.makedirs(f"{C}/{sub}", exist_ok=True)
    added = miss = 0
    for n in man:
        # a reused pair lives under the name it was computed with
        phys = reuse.get(n, n)
        d = pred.get(phys)
        if d is None:
            miss += 1; continue
        shard = os.path.dirname(os.path.dirname(d))
        added += link(f"{d}/embeddings_{phys}.npz", f"{C}/embeddings/embeddings_{n}.npz") == 1
        added += link(f"{d}/pre_affinity_{phys}.npz", f"{C}/structures/pre_affinity_{n}.npz") == 1
        added += link(f"{shard}/processed/mols/{phys}.pkl", f"{C}/mols/{n}.pkl") == 1
        # A reused pair was computed under a different name, and the record JSON
        # carries that name in `id` and in every chain's `msa_id`.  Manifest.load
        # reads the id from the file, so symlinking would hand the trainer the old
        # name: the split list would not match it and the family map would miss it,
        # silently dropping the record into group 0.  Rewrite instead of linking.
        rp_src, rp_dst = f"{shard}/processed/records/{phys}.json", f"{C}/records/{n}.json"
        if phys != n:
            if not os.path.exists(rp_dst) and os.path.exists(rp_src):
                rec = json.load(open(rp_src))
                rec["id"] = n
                for ch in rec.get("chains", []):
                    m = ch.get("msa_id")
                    if isinstance(m, str) and m.startswith(phys):
                        ch["msa_id"] = n + m[len(phys):]
                json.dump(rec, open(rp_dst, "w"))
                added += 1
        else:
            added += link(rp_src, rp_dst) == 1
        for f in glob.glob(f"{shard}/processed/msa/{phys}_*.npz"):
            suffix = os.path.basename(f)[len(phys):]
            added += link(f, f"{C}/msa/{n}{suffix}") == 1
    # repoint any zero-byte member at a non-empty copy
    fixed = 0
    for sub, rel in (("records", "processed/records"), ("msa", "processed/msa"), ("mols", "processed/mols")):
        for f in os.listdir(f"{C}/{sub}"):
            p = f"{C}/{sub}/{f}"
            try:
                if os.path.getsize(os.path.realpath(p)) != 0: continue
            except OSError: pass
            cand = [c for t in TREES
                    for c in glob.glob(f"{t}/boltz_results_*/{rel}/{f}") if os.path.getsize(c) > 0]
            if cand:
                os.remove(p); os.symlink(os.path.realpath(cand[0]), p); fixed += 1
    recs, bad = [], []
    for n in man:
        if not os.path.exists(f"{C}/embeddings/embeddings_{n}.npz"): continue
        rp = f"{C}/records/{n}.json"
        if not os.path.exists(rp): continue
        try: recs.append(json.load(open(rp)))
        except Exception: bad.append(n)
    json.dump({"records": recs}, open(f"{C}/manifest_all.json", "w"))
    mj = f"{C}/manifest.json"
    if not os.path.exists(mj): os.symlink("manifest_all.json", mj)
    print(f"{stream}: requested {len(man)}, missing embedding {miss}, symlinks created {added}, "
          f"0-byte members repaired {fixed}, manifest {len(recs)} records, corrupt {len(bad)}")
