#!/bin/bash
# Train one arm of the paper's main table (Table 3) or one ablation row.
#
#   usage:  TRAIN_SEED=2027 scripts/train/train.sh <method> [max_epochs]
#   SLURM:  TRAIN_SEED=2027 sbatch -J rpr scripts/train/train.sh rpr
#
# <method> is one of
#   ft           plain fine-tuning on the target stream                 (Table 3 row 2)
#   l2sp         + L2-SP anchor to theta_0, lambda = 1                  (row 3)
#   ewc          + EWC anchor, lambda = 2, diagonal Fisher from theta_0 (row 4)
#   od           output distillation on source batches, lambda = 1      (row 5)
#   ur           uniform replay, source:target = 1:1                    (row 6)
#   agem         A-GEM, episodic memory of 32 source batches            (row 7)
#   rpr          RPR (ours), eta = 0.4                                  (row 8)
#   -- ablations (Table 4) --
#   rpr_eta0     RPR with frozen uniform family weights (eta = 0)
#   rpr_eta1     RPR with eta = 1.0
#   rpr_abs      absolute group DRO instead of the reference-relative excess
#   rpr_target   group DRO over the 197 target training families, no rehearsal
#   sourceonly   fine-tune on the source proxy stream alone
#   fam50_ur     uniform replay with a random 50% of the source families
#   fam50_rpr    RPR with a random 50% of the source families
#
# The pretrained Boltz-2 row of Table 3 needs no training; see scripts/eval/README.md.
#
# Required environment:
#   RPR_DATA    the released data tree (consolidated streams + split files)
#   BOLTZ_HOME  Boltz cache holding boltz2_aff.ckpt and mols/   (normally ~/.boltz)
#   RPR_OUT     output directory for this run
#   TRAIN_SEED  training seed; the paper's main table uses 2027
#
# Optional: PAIRWISE=on|off selects whether the target stream carries assay_id, i.e.
# whether the within-assay pairwise loss is active (the paper uses on; off is the
# pairwise ablation).  EQTGT, SPE, MAXTOK, NWORK are described below.
#
# EXTRA_ARGS is appended to the hydra command line verbatim, after everything this
# script sets, so it can override any of it.  A few steps on one GPU, to check that a
# fresh checkout and data root actually run before committing 20 GPU-hours:
#
#   NGPU=1 SPE=20 TRAIN_SEED=2027 RPR_OUT=/tmp/smoke \
#   EXTRA_ARGS="+trainer.limit_train_batches=4 ++trainer.limit_val_batches=2" \
#     scripts/train/train.sh rpr 1
#
# The run is meaningless as a result -- four steps change nothing -- but it exercises
# the configs, the data root, the embeddings cache and the objective.

#SBATCH --nodes=1 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=8 --mem=0 -t 1-00:00:00

set -u
METHOD=${1:?method, see header}
MAXEP=${2:-10}
PAIRWISE=${PAIRWISE:-on}
: "${TRAIN_SEED:?set TRAIN_SEED explicitly (the main table uses 2027)}"
: "${RPR_DATA:?set RPR_DATA to the released data tree}"
: "${BOLTZ_HOME:?set BOLTZ_HOME to the Boltz cache holding boltz2_aff.ckpt and mols/}"
: "${RPR_OUT:?set RPR_OUT to the output directory for this run}"
export TRAIN_SEED PYTHONHASHSEED=$TRAIN_SEED RPR_DATA BOLTZ_HOME RPR_OUT

# Locate the checkout.  This file is also an sbatch script, and sbatch runs a *copy* of
# it from the scheduler's spool directory, where BASH_SOURCE no longer points into the
# repository.  Fall back to $RPR_REPO and then to the directory sbatch was called from.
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
FORK=$REPO/boltz2_rpr
export PYTHONPATH=$FORK/src:${PYTHONPATH:-}
export WANDB_MODE=${WANDB_MODE:-disabled} PYTHONUNBUFFERED=1
# Run every arm for the full number of epochs and select the checkpoint afterwards on
# the clean validation set (protocol IV); in-training early stopping would stop
# different methods at different epochs and entangle the budget with the method.
export NO_EARLY_STOP=${NO_EARLY_STOP:-1}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# A dead rank should end the job quickly rather than hang in an NCCL wait.
export DDP_TIMEOUT_S=${DDP_TIMEOUT_S:-1800}
export TORCH_NCCL_BLOCKING_WAIT=0 TORCH_NCCL_ASYNC_ERROR_HANDLING=1

PY=${PYTHON:-python}
V=$PAIRWISE                       # config suffix: v8on / v8off
FISHER=${FISHER:-$RPR_DATA/fisher_v7.pt}
DRO_COMMON="model.training_args.group_dro=true \
 ++model.training_args.dro_lambda=1.0 \
 ++model.training_args.dro_eps=0.0 \
 +model.training_args.dro_ema_decay=0.9 \
 ++model.training_args.dro_n_source_groups=248"

case "$METHOD" in
  ft)         DATA="data=target_v8${V}";            EXTRA="" ;;
  l2sp)       DATA="data=target_v8${V}";            EXTRA="model.training_args.anchor_reg=l2sp model.training_args.anchor_lambda=1.0" ;;
  ewc)        DATA="data=target_v8${V}";            EXTRA="model.training_args.anchor_reg=ewc model.training_args.anchor_lambda=2.0 +model.training_args.fisher_path=$FISHER" ;;
  # Output distillation only fires on records with group_id != 0, i.e. on source
  # batches, so it needs the 1:1 replay stream; on a target-only stream it would
  # reduce exactly to plain fine-tuning.
  od)         DATA="data=replay_v8${V}";            EXTRA="model.training_args.distill=true model.training_args.distill_lambda=1.0" ;;
  ur)         DATA="data=replay_v8${V}";            EXTRA="" ;;
  agem)       DATA="data=replay_v8${V}";            EXTRA="model.training_args.agem=true model.training_args.agem_mem=32" ;;
  rpr)        DATA="data=replay_dro_v8${V}";        EXTRA="$DRO_COMMON ++model.training_args.dro_eta=${DRO_ETA:-0.4}" ;;
  rpr_eta0)   DATA="data=replay_dro_famuni_v8${V}"; EXTRA="$DRO_COMMON ++model.training_args.dro_eta=0.0" ;;
  rpr_eta1)   DATA="data=replay_dro_v8${V}";        EXTRA="$DRO_COMMON ++model.training_args.dro_eta=1.0" ;;
  rpr_abs)    DATA="data=replay_dro_abs_v8${V}";    EXTRA="$DRO_COMMON ++model.training_args.dro_eta=${DRO_ETA:-0.4}" ;;
  # No rehearsal: group DRO over the 197 target training families, absolute loss.
  rpr_target) DATA="data=target_dro_v8${V}";        EXTRA="model.training_args.group_dro=true ++model.training_args.dro_lambda=1.0 ++model.training_args.dro_eps=0.0 +model.training_args.dro_ema_decay=0.9 ++model.training_args.dro_n_source_groups=197 ++model.training_args.dro_eta=${DRO_ETA:-0.1}" ;;
  sourceonly) DATA="data=sourceonly_v8${V}";        EXTRA="" ;;
  fam50_ur)   DATA="data=replay_v8${V}_fam50";      EXTRA="" ;;
  fam50_rpr)
    # group_dro clamps the group index to [0, n-1]: passing a stale n raises no error
    # and silently folds several families onto a single weight, so read the count from
    # the prep artifact instead of hardcoding it.
    G=$($PY -c "import json,os;print(json.load(open(os.environ['RPR_DATA']+'/fam50/kept_families.json'))['dro_n_source_groups'])")
    [ -n "$G" ] || { echo "FATAL: cannot read dro_n_source_groups from \$RPR_DATA/fam50/kept_families.json"; exit 1; }
    DATA="data=replay_dro_v8${V}_fam50"
    EXTRA="model.training_args.group_dro=true ++model.training_args.dro_lambda=1.0 ++model.training_args.dro_eps=0.0 +model.training_args.dro_ema_decay=0.9 ++model.training_args.dro_n_source_groups=$G ++model.training_args.dro_eta=${DRO_ETA:-0.4}" ;;
  *) echo "unknown method: $METHOD (see the header of $0)"; exit 1 ;;
esac

if [ "$METHOD" = ewc ] && [ ! -f "$FISHER" ]; then
  echo "FATAL: $FISHER missing. EWC without a Fisher matrix is L2-SP."
  echo "       It ships with the data release as \$RPR_DATA/fisher_v7.pt; to rebuild it,"
  echo "       run scripts/data/85_estimate_fisher.py (one GPU, 3-4 h)."
  exit 1
fi

NGPU=${NGPU:-${SLURM_GPUS_ON_NODE:-4}}
ACC=${ACC:-1}                      # batch 5 x 4 GPUs = effective batch 20
# samples_per_epoch equals the target training set size (15,516 pairs).
SPE=${SPE:-15516}
# EQTGT equalises target exposure between target-only and rehearsal arms, which
# otherwise see target data in a 2:1 ratio (prob 1.0 vs prob 0.5):
#   EQTGT=down   halve SPE for target-only arms  -> both see ~5 target passes (paper)
#   EQTGT=up     double SPE for rehearsal arms   -> both see ~10 target passes, 2x cost
# The LR schedule is step-based, so neither choice changes the LR trajectory.
case "$METHOD" in
  od|ur|agem|rpr|rpr_eta0|rpr_eta1|rpr_abs|sourceonly|fam50_ur|fam50_rpr) REPLAY_MODE=1 ;;
  *) REPLAY_MODE=0 ;;
esac
case "${EQTGT:-down}" in
  up)   [ "$REPLAY_MODE" = 1 ] && { SPE=$((SPE*2)); echo "EQTGT=up: rehearsal SPE -> $SPE"; } ;;
  down) [ "$REPLAY_MODE" = 0 ] && { SPE=$((SPE/2)); echo "EQTGT=down: target-only SPE -> $SPE"; } ;;
esac
# max_tokens 512 -> 352: batch 5 x L~413 runs out of memory in the backward pass
# (triangle attention is ~L^3).  352 shrinks the pocket for 4.8% of the target
# training set (heavy atoms > 152) and is applied identically to every arm.
MAXTOK=${MAXTOK:-352}
NWORK=${NWORK:-4}

mkdir -p "$RPR_OUT"
RS=$(ls -t "$RPR_OUT"/csv/version_*/checkpoints/*.ckpt 2>/dev/null | head -1)
[ -n "$RS" ] && RSARG="resume=$RS" || RSARG=""

echo "METHOD=$METHOD SEED=$TRAIN_SEED MAXEP=$MAXEP NGPU=$NGPU ACC=$ACC SPE=$SPE PAIRWISE=$PAIRWISE"
echo "DATA=$DATA"
echo "EXTRA=$EXTRA"
echo "RESUME FROM: ${RS:-<pretrained>}"

LAUNCH=${LAUNCH:-}
[ -n "${SLURM_JOB_ID:-}" ] && LAUNCH="srun --kill-on-bad-exit=1"

cd "$FORK"
$LAUNCH $PY -u "$REPO/scripts/train/train_seeded.py" \
  scripts/train/config_aff/config.yaml paths=release $DATA \
  output="$RPR_OUT" wandb.name="${METHOD}_seed${TRAIN_SEED}" \
  disable_checkpoint=false save_top_k=3 \
  trainer.devices=$NGPU trainer.num_nodes=1 \
  find_unused_parameters=true ddp_static_graph=false \
  trainer.max_epochs=$MAXEP trainer.accumulate_grad_batches=$ACC \
  trainer.val_check_interval=0.5 +trainer.limit_val_batches=200 \
  model.affinity_model_args1.pairformer_args.activation_checkpointing=true \
  model.affinity_model_args1.transformer_args.activation_checkpointing=true \
  model.affinity_model_args2.pairformer_args.activation_checkpointing=true \
  model.affinity_model_args2.transformer_args.activation_checkpointing=true \
  data.pad_to_max_tokens=false data.pad_to_max_atoms=false data.pad_to_max_seqs=false \
  data.samples_per_epoch=$SPE data.batch_size=5 data.max_tokens=$MAXTOK \
  data.num_workers=$NWORK ${EXTRA:-} ${RSARG:-} ${EXTRA_ARGS:-}
RC=$?
echo "DONE $METHOD rc=$RC"
exit $RC
