#!/bin/bash
# =============================================================================
# Step 60 (launcher) -- trunk embeddings for one stream, as a SLURM GPU array.
#
# Replaces the paper pipeline's two near-identical launchers (one per stream) with a
# single script that takes the stream as its argument.
#
# WHAT THIS STEP DOES
#   Each array task K computes the embeddings for YAMLs [K*PER, (K+1)*PER) of the given
#   stream by calling 60_write_embeddings.py.  The worker is idempotent, so a task that
#   is killed or resubmitted only does what is left.
#
# INPUTS
#   $RPR_WORK/peptide_ft6/v7_yamls_{t,s}/*.yaml   (step 50)
#   $BOLTZ_HOME                                   the Boltz cache: boltz2_aff.ckpt, mols/
#
# OUTPUTS
#   $RPR_WORK/peptide_ft6/v7_infer_{t,s}/boltz_results_*/...
#
# EXPECTED RECORD COUNTS
#   target 19,985 YAMLs -> 40 array tasks at PER=500; source 19,996 -> 40 tasks.
#   39,952 complexes in total, 20 s each, ~220 GPU-h, 7.2 TB of uncropped embeddings.
#
# RESOURCE REQUIREMENTS -- the directives below deliberately name no partition/account
#   1 GPU (A100-80GB in the paper's runs), 8 CPU cores, 80 GB RAM, 24 h walltime.
#   Pass your own with `sbatch -p <partition> -A <account>`; #SBATCH cannot expand
#   environment variables.  Logs go to logs/ relative to the submission directory;
#   override with `sbatch -o /path/%x_%a.out -e /path/%x_%a.err`.
#
# RUN
#   mkdir -p logs
#   export RPR_WORK=/path/to/work BOLTZ_HOME=$HOME/.boltz
#   sbatch -p <gpu-partition> -A <account> --array=0-39 \
#          scripts/data/60_write_embeddings.sh t        # target stream
#   sbatch -p <gpu-partition> -A <account> --array=0-39 \
#          scripts/data/60_write_embeddings.sh s        # source stream
#   # PER=250 sbatch ... to halve the slice size
# =============================================================================
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH -t 1-00:00:00
#SBATCH -J rpr_emb
#SBATCH -o logs/%x_%a.out
#SBATCH -e logs/%x_%a.err
set -u

STREAM="${1:?usage: 60_write_embeddings.sh t|s   (t = target, s = source)}"
case "$STREAM" in t|s) ;; *) echo "stream must be t or s" >&2; exit 64 ;; esac

RPR_WORK="${RPR_WORK:-./rpr_work}"
export RPR_WORK
export BOLTZ_HOME="${BOLTZ_HOME:-$HOME/.boltz}"   # must hold boltz2_aff.ckpt and mols/
PYTHON="${PYTHON:-python}"
# Under sbatch this script runs as a copy in the scheduler's spool directory, where
# BASH_SOURCE no longer points into the checkout; fall back to $RPR_REPO and then to
# the directory sbatch was called from.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)" || HERE=""
if [ ! -f "$HERE/60_write_embeddings.sh" ]; then
  for _c in "${RPR_REPO:-}" "${SLURM_SUBMIT_DIR:-}"; do
    if [ -n "$_c" ] && [ -f "$_c/scripts/data/60_write_embeddings.sh" ]; then HERE=$_c/scripts/data; break; fi
  done
fi
[ -f "$HERE/60_write_embeddings.sh" ] || { echo "cannot locate the RPR checkout: set RPR_REPO" >&2; exit 2; }
export RPR_REPO="$(cd "$HERE/../.." && pwd)"

PER=${PER:-500}
K=${SLURM_ARRAY_TASK_ID:-0}
S=$((K*PER)); E=$((S+PER))

"$PYTHON" "$HERE/60_write_embeddings.py" --stream "$STREAM" --root "$RPR_WORK" "$S" "$E"
