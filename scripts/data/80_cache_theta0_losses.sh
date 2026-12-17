#!/bin/bash
# =============================================================================
# Step 80 (launcher) -- the theta_0 reference pass, split over 4 single-GPU shards.
#
# WHAT THIS STEP DOES
#   Same per-record loss as one long pass (batch_size=1, eval mode, theta_0 weights),
#   same SequentialSampler; each array task owns records[K::4] of the source-train list
#   and writes its own JSON, which 81_merge_theta0_losses.py unions and checks against
#   src_train_names_v7.txt.  The limit is derived per shard inside
#   80_cache_theta0_losses.py, so none is passed here.
#
#   This builds theta0_loss_source_v7.json, which RPR requires: without it the objective
#   silently degrades to absolute group DRO (see 80_cache_theta0_losses.py).
#
# INPUTS
#   the training Hydra config and the source data group; $BOLTZ_HOME with boltz2_aff.ckpt
#
# OUTPUTS
#   $RPR_WORK/peptide_ft6/theta0_sh/theta0_loss_source_v7_sh{0..3}.json (+ .ids)
#
# EXPECTED RECORD COUNTS
#   16,175 source-train records in total, ~4,044 per shard.
#
# RESOURCE REQUIREMENTS -- the directives below deliberately name no partition/account
#   1 GPU, 8 CPU cores, 80 GB RAM, 12 h walltime, array 0-3.
#   Pass your own with `sbatch -p <partition> -A <account>`; #SBATCH cannot expand
#   environment variables.  Logs go to logs/ relative to the submission directory.
#
# RUN
#   mkdir -p logs
#   export RPR_WORK=/path/to/work BOLTZ_HOME=$HOME/.boltz
#   export RPR_RELEASE=/path/to/RPR_release        # holds boltz2_rpr/ and scripts/
#   sbatch -p <gpu-partition> -A <account> --array=0-3 \
#          scripts/data/80_cache_theta0_losses.sh            # all four
#   sbatch -p <gpu-partition> -A <account> --array=2 \
#          scripts/data/80_cache_theta0_losses.sh            # resubmit one; it resumes
# =============================================================================
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH -t 12:00:00
#SBATCH -J rpr_theta0
#SBATCH --array=0-3
#SBATCH -o logs/theta0_%A_%a.out
#SBATCH -e logs/theta0_%A_%a.err
set -u

K=${SLURM_ARRAY_TASK_ID:?array task}
RPR_WORK="${RPR_WORK:-./rpr_work}"
# Under sbatch this script runs as a copy in the scheduler's spool directory, where
# BASH_SOURCE no longer points into the checkout; fall back to $RPR_REPO and then to
# the directory sbatch was called from.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)" || HERE=""
if [ ! -f "$HERE/80_cache_theta0_losses.sh" ]; then
  for _c in "${RPR_REPO:-}" "${SLURM_SUBMIT_DIR:-}"; do
    if [ -n "$_c" ] && [ -f "$_c/scripts/data/80_cache_theta0_losses.sh" ]; then HERE=$_c/scripts/data; break; fi
  done
fi
[ -f "$HERE/80_cache_theta0_losses.sh" ] || { echo "cannot locate the RPR checkout: set RPR_REPO" >&2; exit 2; }
export RPR_REPO="$(cd "$HERE/../.." && pwd)"
RPR_RELEASE="${RPR_RELEASE:-$(cd "$HERE/../.." && pwd)}"
FORK="${BOLTZ_FORK:-$RPR_RELEASE/boltz2_rpr}"
P6="${P6:-$RPR_WORK/peptide_ft6}"
PYTHON="${PYTHON:-python}"
CONFIG="${THETA0_CONFIG:-$FORK/scripts/train/config_aff/config.yaml}"
PATHS_GROUP="${THETA0_PATHS:-peptide7}"
DATA_GROUP="${THETA0_DATA:-source_seq_v7}"

mkdir -p "$P6/theta0_sh"
export BOLTZ_HOME="${BOLTZ_HOME:-$HOME/.boltz}"   # must hold boltz2_aff.ckpt and mols/
export PYTHONPATH="$FORK/src:${PYTHONPATH:-}" WANDB_MODE=disabled PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export THETA0_SHARD=$K THETA0_NSHARD=${THETA0_NSHARD:-4}

# Site-specific CUDA shimming: put the pip-installed NVIDIA runtime libraries ahead of
# the system ones.  Harmless where the CUDA stack is already consistent.
CLB=$("$PYTHON" -c "import os,nvidia;print(os.path.dirname(nvidia.__file__))" 2>/dev/null || true)
[ -n "$CLB" ] && export LD_LIBRARY_PATH="$CLB/cu13/lib:${LD_LIBRARY_PATH:-}"

cd "$FORK"
"$PYTHON" -u "$HERE/80_cache_theta0_losses.py" "$CONFIG" "paths=$PATHS_GROUP" \
  trainer.devices=1 data.num_workers=4 \
  "data=$DATA_GROUP" data.batch_size=1 data.samples_per_epoch=20000 \
  "+theta0_out=$P6/theta0_sh/theta0_loss_source_v7_sh$K.json" +theta0_every=200
RC=$?
echo "DONE theta0 shard $K rc=$RC"
exit $RC
