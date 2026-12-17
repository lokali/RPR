#!/bin/bash
# Affinity-head predictions for one model x one evaluation set, read from the cached
# embeddings (see predict.py for why the trunk is not re-run).
#
#   usage:  scripts/eval/predict.sh <eval_set> <out.json> [checkpoint] [limit]
#   SLURM:  sbatch -J p_<tag> scripts/eval/predict.sh target_test_v8 /path/out.json [ckpt]
#
# <eval_set> is one of the data configs under
# boltz2_rpr/scripts/train/config_aff/data/eval_*.yaml, i.e. one of
#   target_test_v8  source_test  target_val_v8  pb_PpI_ba  pb_nc_PpI_ba
# With no <checkpoint> the pretrained affinity head theta_0 is evaluated, which is the
# "Pretrained Boltz-2" row of Table 3.
#
# Required environment:
#   RPR_DATA    the released data tree (manifests, consolidated streams, embeddings)
#   BOLTZ_HOME  Boltz cache holding boltz2_aff.ckpt and mols/   (normally ~/.boltz)
# Optional environment:
#   RPR_OUT     only read by the hydra paths group; defaults to the output directory
#               of this prediction, since prediction writes no checkpoints
#   PYTHON      interpreter to use (default: python)
#   DEVICES     trainer.devices (default 1); prediction is single-GPU by design
#   NWORK       dataloader workers (default 4)
#   LOGDIR      where SLURM writes its logs (default: dirname of <out.json>)

#SBATCH --gres=gpu:1 --cpus-per-task=8 --mem=100G -t 8:00:00

set -u
SET=${1:?eval set: target_test_v8|source_test|target_val_v8|pb_PpI_ba|pb_nc_PpI_ba}
OUT=${2:?output json}
CK=${3:-}
LIM=${4:-1000000000}

: "${RPR_DATA:?set RPR_DATA to the released data tree}"
: "${BOLTZ_HOME:?set BOLTZ_HOME to the Boltz cache holding boltz2_aff.ckpt and mols/}"

# Locate the checkout.  This file is also an sbatch script, and sbatch runs a *copy* of
# it from the scheduler's spool directory, where BASH_SOURCE no longer points into the
# repository.  Fall back to $RPR_REPO (pipeline.sh exports it) and then to the directory
# sbatch was called from.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd) || REPO=""
if [ ! -d "$REPO/boltz2_rpr" ]; then
  for _c in "${RPR_REPO:-}" "${SLURM_SUBMIT_DIR:-}"; do
    if [ -n "$_c" ] && [ -d "$_c/boltz2_rpr" ]; then REPO=$_c; break; fi
  done
fi
[ -d "$REPO/boltz2_rpr" ] || {
  echo "cannot locate the RPR checkout (sbatch hides it): set RPR_REPO to it" >&2
  exit 2
}
export RPR_REPO=$REPO
HERE=$REPO/scripts/eval
FORK=$REPO/boltz2_rpr
PY=${PYTHON:-python}

mkdir -p "$(dirname "$OUT")"
export LOGDIR=${LOGDIR:-$(dirname "$OUT")}
mkdir -p "$LOGDIR"

# Prediction writes nothing to RPR_OUT, but the hydra paths group resolves it eagerly.
export RPR_DATA BOLTZ_HOME
export RPR_OUT=${RPR_OUT:-$(dirname "$OUT")}
export PYTHONPATH=$FORK/src:${PYTHONPATH:-}
export WANDB_MODE=${WANDB_MODE:-disabled} PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Make the featuriser's randomness a deterministic function of the record id, so that
# re-predicting the same checkpoint gives the same numbers (see trainingv3.py).  Unset
# it to get the unseeded behaviour the published prediction files were produced with.
export RPR_FEATS_SEED=${RPR_FEATS_SEED:-43}

# pip-installed CUDA runtimes ship inside the nvidia package rather than on the system
# library path; add them if they are there, and carry on silently if they are not.
CLB=$("$PY" -c "import os,nvidia;print(os.path.dirname(nvidia.__file__))" 2>/dev/null || true)
[ -n "${CLB:-}" ] && [ -d "$CLB/cu13/lib" ] && export LD_LIBRARY_PATH=$CLB/cu13/lib:${LD_LIBRARY_PATH:-}

# The checkpoint goes through the environment: its file name contains "=", which hydra
# would parse as a second assignment (see predict.py).
[ -n "$CK" ] && export PRED_CKPT_ENV="$CK"

echo "SET=$SET OUT=$OUT CKPT=${CK:-<pretrained theta_0>} LIMIT=$LIM"
cd "$FORK"
"$PY" -u "$HERE/predict.py" \
  scripts/train/config_aff/config.yaml paths=release "data=eval_$SET" \
  "trainer.devices=${DEVICES:-1}" "data.num_workers=${NWORK:-4}" \
  "+pred_out=$OUT" "+pred_limit=$LIM"
RC=$?
echo "DONE rc=$RC"
exit $RC
