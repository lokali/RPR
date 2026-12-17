"""Step 36 -- the ligand-block split for both streams.

WHAT THIS STEP DOES
    Splitting on individual pairs leaks: a ligand measured against several proteins, or
    an assay whose compounds are scattered across splits, puts training information in
    the test set.  So *blocks* are split, never records.

    Both domains use one chemical identity (boltz.data.parse.schema.standardize, the
    same function the featuriser applies), so "same key" means "same model input".
    Records whose identity cannot be computed are excluded, never merged under null.

    Target blocks join records sharing a ligand key OR a known assay key; source blocks
    join on the ligand key alone, because the source test asks whether the model forgot
    small molecules, not whether it generalises to a new experiment.  Blocks are never
    split.  Allocation is family-stratified; within a layer the next block goes to
    whichever of val/test has the larger *fraction* of its quota left, so neither set is
    systematically served the other's leftovers.  Blocks that fit neither go to train;
    nothing is discarded for quota reasons.  Target quotas are capped at min(60, 40%)
    per family -- without the cap one family supplies a quarter of the test set and the
    effective number of independent units collapses.

    Outputs are written only after every hard assertion passes: no id duplicated, the
    union equal to the eligible input, no ligand key across any pair of splits, and for
    the target no *known* assay across any pair of splits.

    NOTE: this is the paper's ligand-disjoint split.  The experiments keep it for the
    source stream only; the target stream uses the family-disjoint split of step 40.

INPUTS
    manifest_target_v7.json (step 17), manifest_source_v7.json (step 19),
    ligand_key_v7.json + exclusions_v7.json (step 35),
    fam/fam_cluster.tsv + fam/seqs.json (steps 18, 30)

OUTPUTS, per stream
    split_<stream>_v7.json            {"train": [...], "val": [...], "test": [...]}
    block_map_<stream>_v7.json        record -> block index
    family_alloc_<stream>_v7.json     per-family train/val/test counts
    train_family_map_<stream>_v7.json train record -> family (the group-DRO groups)
    {,src_}{train,val,test}_names_v7.txt  plain name lists; DatasetConfig `split:`
                                      takes a text file
    exclusions_final_v7.json, split_report_v7.txt

EXPECTED RECORD COUNTS  (reproduces split_report_v7.txt)
    target  19,985 in, 26 excluded (pepbench ligand overlap) -> 19,959 eligible,
            2,409 blocks, 355 real families
            train 16,304 (81.7%) / val 1,787 (9.0%) / test 1,868 (9.4%)
            train holds 700 proteins, 7,687 ligands, 335 families, 1,120 assays
            88.2% of train records can be paired inside their own assay
    source  19,996 in, 3 excluded (3D conformer failure) -> 19,993 eligible,
            16,974 blocks, 248 real families
            train 16,175 (80.9%) / val 1,909 (9.5%) / test 1,909 (9.5%)
            99.7% of val and test records come from assays seen in training --
            deliberate, and the number the paper reads as retention on unseen
            compounds of seen assays

WHERE IT RUNS / COST
    One CPU task, ~5 min, < 8 GB RAM.

RUN
    python scripts/data/36_split_ligand_blocks.py --root $RPR_WORK
"""
import argparse
import json, collections, random, hashlib, os
from pathlib import Path

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--in", dest="indir", default=None,
                help="directory holding the manifests and step-35 outputs; "
                     "default <root>/peptide_ft6")
ap.add_argument("--out", dest="outdir", default=None,
                help="output directory; default = --in")
ap.add_argument("--seed", type=int, default=0, help="allocation seed (default 0)")
args = ap.parse_args()

P6 = str(Path(args.indir) if args.indir else Path(args.root) / "peptide_ft6")
OUTD = str(Path(args.outdir) if args.outdir else P6)
os.makedirs(OUTD, exist_ok=True)

SEED = args.seed
T_CAP, T_FRAC = 60, 0.40      # target: cap keeps one large family from owning the test set
S_FRAC = 0.10                 # source: no cap, plain 10% per layer

def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

def components(names, keyfuncs):
    """Union-find over records; each keyfunc returns a grouping key or None."""
    parent = {n: n for n in names}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for kf in keyfuncs:
        by = collections.defaultdict(list)
        for n in names:
            k = kf(n)
            if k is None: continue          # unknown assay: never an edge
            by[k].append(n)
        for g in by.values():
            for x in g[1:]:
                a, b = find(g[0]), find(x)
                if a != b: parent[a] = b
    comp = collections.defaultdict(list)
    for n in names: comp[find(n)].append(n)
    return [sorted(v) for v in comp.values()]

def allocate(blocks, famof, budget_of, seed):
    """Family-stratified, block-level, symmetric val/test priority."""
    rng = random.Random(seed)
    dom = [collections.Counter(famof(n) for n in b).most_common(1)[0][0] for b in blocks]
    layers = collections.defaultdict(list)
    for b, f in zip(blocks, dom): layers[f].append(b)
    split = {"train": [], "val": [], "test": []}
    for f in sorted(layers):
        bs = sorted(layers[f], key=lambda b: (len(b), b[0]))
        rng.shuffle(bs)
        npair = sum(len(b) for b in bs)
        if len(bs) < 3:                     # too few blocks to hold anything out
            for b in bs: split["train"] += b
            continue
        budget = budget_of(npair)
        left = {"test": budget, "val": budget}
        for b in bs:
            # larger remaining fraction wins; fixed-seed key breaks exact ties
            order = sorted(("test", "val"),
                           key=lambda t: (-(left[t] / budget), rng.random()))
            for tag in order:
                if left[tag] > 0 and len(b) <= left[tag]:
                    split[tag] += b; left[tag] -= len(b); break
            else:
                split["train"] += b
    return {k: sorted(v) for k, v in split.items()}, dict(zip(range(len(blocks)), dom))

# ---------------------------------------------------------------- inputs
tgt = json.load(open(f"{P6}/manifest_target_v7.json"))
src = json.load(open(f"{P6}/manifest_source_v7.json"))
LK = json.load(open(f"{P6}/ligand_key_v7.json"))
excl_in = json.load(open(f"{P6}/exclusions_v7.json"))

rep = {}
for line in open(f"{P6}/fam/fam_cluster.tsv"):
    r, m = line.split(); rep[m] = r
seqs = json.load(open(f"{P6}/fam/seqs.json"))
tfam_of_seq = {seqs["tgt"][int(m[1:])]: r for m, r in rep.items() if m[0] == "T"}

pb_bad = set(excl_in["pepbench_overlap"]["nc-PpI_ba"]["with_target"]) | \
         set(excl_in["pepbench_overlap"]["PpI_ba"]["with_target"])
# RDKit cannot embed a 3D conformer for these three ligands, and boltz's own
# fallback (ETKDGv3, then useRandomCoords) fails on them too, so no featuriser run
# can ever produce their input.  Dropping them costs 3 of 19,996 source pairs and
# no family: every family keeps its train, val and test coverage.
CONFORMER_FAIL = ("s6_001656", "s6_001658", "s6_001695")

excluded = {
    "target": {n: "ligand identity unavailable" for n in excl_in["target_ident_fail"]},
    "source": {n: "ligand identity unavailable" for n in excl_in["source_ident_fail"]},
}
for n in CONFORMER_FAIL:
    excluded["source"][n] = "3D conformer generation fails (RDKit ETKDGv3 and random-coords fallback)"
for n, k in LK["target"].items():
    if k in pb_bad: excluded["target"][n] = "ligand shared with pepbench external benchmark"

report = []
def say(s):
    report.append(s); print(s)

results = {}
for dom_name, man, keyname in (("target", tgt, "target"), ("source", src, "source")):
    K = LK[keyname]
    names = sorted(n for n in man if n not in excluded[dom_name])
    if dom_name == "target":
        famof = lambda n: tfam_of_seq.get(man[n]["protein_seq"], "UNASSIGNED")
        protof = lambda n: man[n]["protein_seq"]
        assayof = lambda n: man[n].get("assay_id") or None
        keyfuncs = [lambda n: K[n], assayof]
        budget_of = lambda npair: min(T_CAP, max(1, int(T_FRAC * npair)))
    else:
        famof = lambda n: man[n]["family"]
        protof = lambda n: man[n]["seq"]
        assayof = lambda n: man[n].get("assay_id") or None
        keyfuncs = [lambda n: K[n]]
        budget_of = lambda npair: max(1, int(S_FRAC * npair))

    blocks = components(names, keyfuncs)
    split, _ = allocate(blocks, famof, budget_of, SEED)
    N = len(names)

    # ------------------------------------------------------ hard assertions
    allids = set(names)
    got = [i for v in split.values() for i in v]
    assert len(got) == len(set(got)), f"{dom_name}: duplicate id across/within splits"
    assert set(got) == allids, f"{dom_name}: union != eligible input"
    for a in ("train", "val", "test"):
        assert len(split[a]) == len(set(split[a])), f"{dom_name}/{a}: duplicate within set"
        for b in ("train", "val", "test"):
            if a < b:
                assert not (set(split[a]) & set(split[b])), f"{dom_name}: {a}/{b} id overlap"
                la = {K[n] for n in split[a]}; lb = {K[n] for n in split[b]}
                assert not (la & lb), f"{dom_name}: {a}/{b} share {len(la & lb)} ligand keys"
    if dom_name == "target":
        for a in ("train", "val", "test"):
            for b in ("train", "val", "test"):
                if a < b:
                    aa = {assayof(n) for n in split[a] if assayof(n)}
                    bb = {assayof(n) for n in split[b] if assayof(n)}
                    assert not (aa & bb), f"target: {a}/{b} share {len(aa & bb)} known assays"

    # ------------------------------------------------------ report
    real_fams = {famof(n) for n in names}
    say(f"\n=== {dom_name}  seed={SEED} "
        + (f"cap={T_CAP} frac={T_FRAC}" if dom_name == "target" else f"frac={S_FRAC}"))
    say(f"manifest {len(man)} records, excluded {len(excluded[dom_name])} -> eligible {N}"
        f" / {len(blocks)} blocks / {len(real_fams)} real families")
    for tag in ("train", "val", "test"):
        s = split[tag]; c = collections.Counter(famof(n) for n in s); t = len(s)
        kish = t * t / sum(x * x for x in c.values())
        say("  %-5s %6d (%5.1f%%)  %4d proteins  %5d ligands  %3d families  %4d assays  Kish=%6.1f" % (
            tag, t, 100 * t / N, len({protof(n) for n in s}), len({K[n] for n in s}),
            len(c), len({assayof(n) for n in s if assayof(n)}), kish))
    fr = {tag: 100 * len(split[tag]) / N for tag in split}
    ok = 78 <= fr["train"] <= 82 and all(8 <= fr[t] <= 12 for t in ("val", "test"))
    say(f"  proportions within train 78-82% / val,test 8-12%: "
        f"{'yes' if ok else 'no -- see the cause below'}")
    ftr = {famof(n) for n in split["train"]}
    for tag in ("val", "test"):
        ft = {famof(n) for n in split[tag]}
        say(f"  {tag} families {len(ft)}, covered by train {len(ft & ftr)}")
        pt = {protof(n) for n in split[tag]}; ptr = {protof(n) for n in split["train"]}
        say(f"        proteins {len(pt)}, seen {len(pt & ptr)} / unseen {len(pt - ptr)}")
    if dom_name == "target":
        for tag in ("train", "val", "test"):
            k = sum(1 for n in split[tag] if assayof(n)); t = len(split[tag])
            say(f"  {tag} assay known {k} / unknown {t - k}")
    else:
        atr = {assayof(n) for n in split["train"] if assayof(n)}
        for tag in ("val", "test"):
            sh = sum(1 for n in split[tag] if assayof(n) in atr)
            say(f"  {tag} records whose assay overlaps train: {sh}/{len(split[tag])} "
                f"({100*sh/len(split[tag]):.1f}%) -- deliberately allowed for the source")
    # same-assay pairable fraction in train (the pairwise loss needs >=2 per assay)
    ca = collections.Counter(assayof(n) for n in split["train"] if assayof(n))
    pairable = sum(v for v in ca.values() if v >= 2)
    say(f"  train records that can be paired inside their own assay: "
        f"{pairable}/{len(split['train'])} "
        f"({100*pairable/len(split['train']):.1f}%), over {sum(1 for v in ca.values() if v>=2)} assays")

    rows = []
    for f in sorted(real_fams):
        r = {tag: sum(1 for n in split[tag] if famof(n) == f) for tag in split}
        tot = sum(r.values())
        rows.append({"family": f, **r, "total": tot,
                     "test_frac": round(r["test"] / tot, 4) if tot else 0.0})
    bmap = {n: i for i, b in enumerate(blocks) for n in b}
    results[dom_name] = {"split": split, "rows": rows, "bmap": bmap,
                         "famof": {n: famof(n) for n in names}}

# ---------------------------------------------------------------- publish
for dom_name in ("target", "source"):
    r = results[dom_name]
    json.dump(r["split"], open(f"{OUTD}/split_{dom_name}_v7.json", "w"), indent=0)
    json.dump(r["bmap"], open(f"{OUTD}/block_map_{dom_name}_v7.json", "w"), indent=0)
    json.dump(r["rows"], open(f"{OUTD}/family_alloc_{dom_name}_v7.json", "w"), indent=0)
    json.dump({n: r["famof"][n] for n in r["split"]["train"]},
              open(f"{OUTD}/train_family_map_{dom_name}_v7.json", "w"), indent=0)
    # plain name lists: the DatasetConfig `split:` field takes a text file
    pre = "" if dom_name == "target" else "src_"
    for tag in ("train", "val", "test"):
        with open(f"{OUTD}/{pre}{tag}_names_v7.txt", "w") as fh:
            fh.write("\n".join(r["split"][tag]) + "\n")
json.dump(excluded, open(f"{OUTD}/exclusions_final_v7.json", "w"), indent=1)

say("\n=== SHA256 ===")
# Inputs and outputs live under the data directory; the two scripts that fix the
# split live beside this file in the release tree, so they are hashed from there.
files = [f"{P6}/manifest_target_v7.json", f"{P6}/manifest_source_v7.json",
         f"{P6}/fam/fam_cluster.tsv", f"{P6}/fam/seqs.json",
         f"{P6}/ligand_key_v7.json",
         str(Path(__file__).resolve()),
         str(Path(__file__).resolve().with_name("35_identity_audit.py")),
         f"{OUTD}/exclusions_final_v7.json"]
for d in ("target", "source"):
    files += [f"{OUTD}/split_{d}_v7.json", f"{OUTD}/block_map_{d}_v7.json",
              f"{OUTD}/family_alloc_{d}_v7.json", f"{OUTD}/train_family_map_{d}_v7.json"]
    pre = "" if d == "target" else "src_"
    files += [f"{OUTD}/{pre}{t}_names_v7.txt" for t in ("train", "val", "test")]
for f in files:
    say(f"  {sha(f)[:16]}  {os.path.basename(f)}")
open(f"{OUTD}/split_report_v7.txt", "w").write("\n".join(report) + "\n")
print(f"\nreport written to {OUTD}/split_report_v7.txt")
