"""Step 50 -- attach alignments, write the Boltz YAMLs, and work out what still needs computing.

WHAT THIS STEP DOES
    For every record in both manifests: find the a3m whose query sequence matches the
    record's protein, write a Boltz input YAML pointing at it, and classify the record
    as reusable / to-compute / waiting-on-MSA.

    Reuse is matched on (protein sequence, ligand SMILES), not on names: the source draw
    of step 19 assigned fresh identifiers, so several thousand embeddings computed under
    the earlier naming are the same pair under a different label and must not be
    recomputed.  That is also why the earlier-generation inference trees stay in
    --infer-tree: they hold real, reusable embeddings.  Conversely, this pipeline's own
    output trees have to be in the list too -- without them a pair computed by this very
    pipeline is reported as still-to-do, which over-stated the source backlog by 12,240
    pairs.  (Step 60 skips an existing npz regardless, so nothing was ever recomputed;
    only the progress numbers were wrong.)

    assay_id goes into every YAML.  Without it the within-assay difference loss, weighted
    2.0 against the absolute term, silently contributes nothing: the sampler finds no
    second record of the same assay in the batch, the pairwise term has no pair, and the
    run trains on the absolute term alone while reporting a normal loss curve.

INPUTS
    --target / --source manifests (steps 17, 19)
    --a3m-tree  (repeatable) directories searched recursively for *.a3m -- every
                alignment ever computed, including earlier generations
    --infer-tree / --yaml-dir pairs (repeatable, in the same order) -- inference output
                trees and the YAML directories they were driven from, for reuse matching

OUTPUTS
    <root>/peptide_ft6/v7_yamls_t/*.yaml and v7_yamls_s/*.yaml
    v7_reuse_<stream>.json    record -> the name its embedding was computed under
    v7_todo_<stream>.json     records needing a fresh embedding
    v7_blocked_<stream>.json  records whose protein has no alignment yet

EXPECTED RECORD COUNTS
    19,985 target + 19,996 source = 39,981 records to place; 39,952 complexes end up
    with an embedding (Table "Compute and storage for this study").  v7_blocked_* must
    be empty before step 60 is launched -- alignment availability removes nothing from
    either stream.

WHERE IT RUNS / COST
    One CPU task, ~20 min (dominated by reading the first two lines of every a3m).

RUN
    python scripts/data/50_build_yaml_records.py --root $RPR_WORK
"""
import argparse
import json, glob, os
from pathlib import Path

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")

# Relative to --root.  The first four are this pipeline's own alignment trees; the rest
# are earlier generations kept because their alignments are still valid for the same
# protein sequence.
DEFAULT_A3M_TREES = [
    "peptide_ft6/v7_msa_chunks/out_*/*.a3m",
    "msa_local/probe_msas_final/*.a3m",
    "_keep/msa_a3m/*.a3m",
    "peptide_ft6/msa_chunks/out_*/*.a3m",
    "peptide_ft6/src_msa_chunks/out_*/*.a3m",
    "smallmol_big/msa_chunks/out_*/*.a3m",
]
# (inference tree, the yaml directory it was driven from), relative to --root.
DEFAULT_INFER_TREES = [
    ("peptide_ft6/v7_infer_t", "peptide_ft6/v7_yamls_t"),
    ("peptide_ft6/v7_infer_s", "peptide_ft6/v7_yamls_s"),
    ("peptide_ft4/infer_all", "peptide_ft4/yamls"),
    ("peptide_ft6/infer_all", "peptide_ft6/yamls"),
    ("peptide_ft6/src_infer", "peptide_ft6/src_yamls"),
]

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--target", default=None,
                help="default <root>/peptide_ft6/manifest_target_v7.json")
ap.add_argument("--source", default=None,
                help="default <root>/peptide_ft6/manifest_source_v7.json")
ap.add_argument("--a3m-tree", dest="a3m_trees", action="append", default=None,
                help="glob of a3m files, absolute or relative to --root; repeatable")
ap.add_argument("--infer-tree", dest="infer_trees", action="append", default=None,
                help="inference output tree; repeatable, paired positionally with --yaml-dir")
ap.add_argument("--yaml-dir", dest="yaml_dirs", action="append", default=None,
                help="YAML directory an --infer-tree was driven from; repeatable")
ap.add_argument("--out", dest="out", default=None,
                help="output directory; default <root>/peptide_ft6")
args = ap.parse_args()

B = str(Path(args.root))
P6 = str(Path(args.out) if args.out else Path(B) / "peptide_ft6")
TGT_IN = args.target or f"{P6}/manifest_target_v7.json"
SRC_IN = args.source or f"{P6}/manifest_source_v7.json"

def _abs(p):
    return p if os.path.isabs(p) else f"{B}/{p}"

a3m_patterns = [_abs(p) for p in (args.a3m_trees or DEFAULT_A3M_TREES)]
if args.infer_trees:
    if not args.yaml_dirs or len(args.yaml_dirs) != len(args.infer_trees):
        ap.error("--infer-tree and --yaml-dir must be given the same number of times")
    infer_pairs = [(_abs(t), _abs(y)) for t, y in zip(args.infer_trees, args.yaml_dirs)]
else:
    infer_pairs = [(_abs(t), _abs(y)) for t, y in DEFAULT_INFER_TREES]

def qseq(p):
    try:
        with open(p) as fh:
            for line in fh:
                if line.startswith("#"): continue
                if line.startswith(">"):
                    s = ""
                    for l2 in fh:
                        if l2.startswith(">"): break
                        s += l2.strip()
                    return s.replace("-", "").upper()
    except Exception:
        return None

a3m = {}
for pat in a3m_patterns:
    for f in glob.glob(pat):
        s = qseq(f)
        if s: a3m.setdefault(s, f)
print(f"a3m available: {len(a3m)}")

# embeddings already computed, indexed by (protein, ligand) rather than by name
key2emb = {}
for tree, yamls in infer_pairs:
    done = {os.path.basename(os.path.dirname(p))
            for p in glob.glob(f"{tree}/boltz_results_*/predictions/*/embeddings_*.npz")}
    for y in glob.glob(f"{yamls}/*.yaml"):
        n = os.path.basename(y)[:-5]
        if n not in done: continue
        seq = smi = None
        for line in open(y):
            t = line.strip()
            if t.startswith("sequence:") and seq is None: seq = t.split(":", 1)[1].strip()
            elif t.startswith("smiles:"): smi = t.split(":", 1)[1].strip().strip("'\"")
        if seq and smi: key2emb.setdefault((seq, smi), n)
print(f"embeddings already computed (indexed by content): {len(key2emb)}")

for stream, mf, ydir, seqk, smik in (
        ("target", TGT_IN, "v7_yamls_t", "protein_seq", "smiles"),
        ("source", SRC_IN, "v7_yamls_s", "seq", "smiles")):
    man = json.load(open(mf))
    os.makedirs(f"{P6}/{ydir}", exist_ok=True)
    reuse, todo, blocked = {}, [], []
    for n, v in man.items():
        k = (v[seqk], v[smik])
        if k in key2emb:
            reuse[n] = key2emb[k]; continue
        p = a3m.get(v[seqk].upper())
        if not p: blocked.append(n); continue
        todo.append(n)
        aid = v.get("assay_id")
        line = f"      assay_id: {aid}\n" if aid else ""
        open(f"{P6}/{ydir}/{n}.yaml", "w").write(
            "version: 1\nsequences:\n  - protein:\n      id: A\n"
            f"      sequence: {v[seqk]}\n      msa: {p}\n"
            f"  - ligand:\n      id: B\n      smiles: '{v[smik]}'\n"
            "properties:\n  - affinity:\n      binder: B\n"
            f"      value: {v['label_log_uM']}\n{line}")
    print(f"{stream}: total {len(man)}  reused {len(reuse)}  to compute {len(todo)}  "
          f"waiting on MSA {len(blocked)}")
    json.dump(reuse, open(f"{P6}/v7_reuse_{stream}.json", "w"))
    json.dump(sorted(todo), open(f"{P6}/v7_todo_{stream}.json", "w"))
    json.dump(sorted(blocked), open(f"{P6}/v7_blocked_{stream}.json", "w"))
