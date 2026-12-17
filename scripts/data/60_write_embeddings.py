"""Step 60 -- trunk embeddings for one slice of one stream.  Worker for 60_write_embeddings.sh.

WHAT THIS STEP DOES
    Runs `boltz predict --write_embeddings` over a contiguous slice of a stream's YAML
    directory, with the inference settings the paper reports: 3 recycling steps, 50
    sampling steps, one diffusion sample, one GPU.

    Idempotent: skips pairs whose npz already exists, so a resubmitted array task costs
    only what it has left to do.  It reads the YAML *directory* rather than a fixed list,
    so a second invocation after more alignments land picks up the newly written YAMLs
    without any bookkeeping.

INPUTS
    --stream t|s  which stream (target / source)
    --yaml-dir    default <root>/peptide_ft6/v7_yamls_<stream>  (step 50)
    start, end    slice bounds over the sorted YAML names
    $BOLTZ_HOME   the Boltz cache, holding boltz2_aff.ckpt and mols/ (default ~/.boltz)

OUTPUTS
    --out-dir     default <root>/peptide_ft6/v7_infer_<stream>
                  boltz_results_<slice>/predictions/<name>/embeddings_<name>.npz
                  and pre_affinity_<name>.npz, plus processed/{records,msa,mols}

EXPECTED RECORD COUNTS
    39,952 complexes across both streams, 20 s per complex, ~220 GPU-h, 7.2 TB of
    uncropped embeddings (median 0.20 GB, mean 0.34 GB each).  This is the expensive
    step and the one the released data bundle cannot replace.

WHERE IT RUNS / COST
    One A100-80GB GPU per array task, 8 CPU cores, 80 GB RAM, 24 h walltime;
    500 YAMLs per task by default (~2.8 h).

RUN
    python scripts/data/60_write_embeddings.py --stream t 0 500
    # normally via: scripts/data/60_write_embeddings.sh  (SLURM array, both streams)
"""
import argparse
import os
import subprocess, glob
from pathlib import Path

DEFAULT_ROOT = os.environ.get(
    "RPR_WORK", "./rpr_work")
DEFAULT_BOLTZ_SRC = os.environ.get(
    "BOLTZ_SRC", str(Path(__file__).resolve().parents[2] / "boltz2_rpr" / "src"))

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--stream", required=True, choices=("t", "s"),
                help="t = target stream, s = source stream")
ap.add_argument("start", type=int, help="first index into the sorted YAML list")
ap.add_argument("end", type=int, help="one past the last index")
ap.add_argument("--root", default=DEFAULT_ROOT, help="working tree (default: $RPR_WORK)")
ap.add_argument("--in", dest="ydir", default=None,
                help="YAML directory; default <root>/peptide_ft6/v7_yamls_<stream>")
ap.add_argument("--out", dest="odir", default=None,
                help="output tree; default <root>/peptide_ft6/v7_infer_<stream>")
ap.add_argument("--boltz-src", default=DEFAULT_BOLTZ_SRC,
                help="Boltz source tree put on PYTHONPATH "
                     "(default: $BOLTZ_SRC, else <release>/boltz2_rpr/src)")
ap.add_argument("--boltz-bin", default=os.environ.get("BOLTZ_BIN", "boltz"),
                help="the boltz CLI to invoke (default: $BOLTZ_BIN, else `boltz`)")
args = ap.parse_args()

stream, s, e = args.stream, args.start, args.end
P6 = Path(args.root) / "peptide_ft6"
ydir = str(Path(args.ydir) if args.ydir else P6 / f"v7_yamls_{stream}")
odir = str(Path(args.odir) if args.odir else P6 / f"v7_infer_{stream}")

names = sorted(os.path.basename(y)[:-5] for y in glob.glob(f"{ydir}/*.yaml"))[s:e]
done = {os.path.basename(os.path.dirname(p))
        for p in glob.glob(f"{odir}/boltz_results_*/predictions/*/embeddings_*.npz")}
names = [n for n in names if n not in done]
if not names:
    print("empty"); raise SystemExit(0)
ind = Path(f"{odir}/inputs/{s}_{e}"); ind.mkdir(parents=True, exist_ok=True)
for n in names:
    (ind / f"{n}.yaml").write_text(Path(f"{ydir}/{n}.yaml").read_text())

env = os.environ.copy()
env["PYTHONPATH"] = f"{args.boltz_src}:" + env.get("PYTHONPATH", "")
# Site-specific CUDA shimming.  On the paper's cluster the installed cuBLAS is older
# than what the cuequivariance kernels need, so a private cuBLAS 12 is LD_PRELOADed
# ahead of it.  Leave $RPR_CUBLAS_DIR unset on a machine whose CUDA stack is already
# consistent and nothing below has any effect.
_cub = os.environ.get("RPR_CUBLAS_DIR", "")
extra = [p for p in (_cub, *os.environ.get("RPR_LD_EXTRA", "").split(":")) if p]
if extra:
    env["LD_LIBRARY_PATH"] = ":".join(extra + [env.get("LD_LIBRARY_PATH", "")])
if _cub:
    env["LD_PRELOAD"] = f"{_cub}/libcublas.so.12" + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")

cmd = [args.boltz_bin, "predict", str(ind),
       "--out_dir", odir, "--model", "boltz2", "--write_embeddings",
       "--devices", "1", "--recycling_steps", "3", "--sampling_steps", "50",
       "--diffusion_samples", "1", "--override"]
print(f"[{stream} {s}:{e}) {len(names)} yamls", flush=True)
r = subprocess.run(cmd, env=env)
print(f"done rc={r.returncode}", flush=True)
