#!/bin/bash
# Full evaluation chain for the paper's main table, in four stages:
#
#   1  wait for training to finish (SLURM only; skipped with LOCAL=1)
#   2  predict EVERY retained checkpoint of every run on the COMPLETE target validation
#      set with augmentation disabled.  The in-training validation signal cannot be used
#      for selection: it looks at 200 batches with the pocket augmentation still on, and
#      in the predecessor of this pipeline that noise picked the wrong checkpoint for 10
#      of the 11 methods.
#   3  select one checkpoint per run by the median within-family Spearman on that clean
#      validation set (protocol IV; see select_checkpoint.py)
#   4  predict the selected checkpoints on the four test sets, plus the theta_0
#      (pretrained, no checkpoint) baseline, then assemble Table 3
#
# The selection statistic is the same statistic the paper reports (Fam. rho): pooled
# correlations fluctuate by about 4.5x across splits of this corpus, the per-family
# median does not.
#
#   usage:  scripts/eval/pipeline.sh [stage ...]        # default: all four
#           LOCAL=1 scripts/eval/pipeline.sh            # sequential, no SLURM
#           STAGES="3 4" scripts/eval/pipeline.sh       # same as passing 3 4
#
# Required environment:
#   RPR_DATA    the released data tree
#   BOLTZ_HOME  Boltz cache holding boltz2_aff.ckpt and mols/
#   RPR_RUNS    directory holding the training runs, one subdirectory per run, each with
#               csv/version_*/checkpoints/*.ckpt (this is each run's RPR_OUT)
#   RPR_EVAL    directory for predictions, the selection file and the table
# Optional environment:
#   RUNS        space-separated run names (subdirectories of RPR_RUNS) to evaluate.
#               Default: every subdirectory of RPR_RUNS that holds checkpoints.
#   SEED        training seed written into the test prediction file names (default 2027)
#   PYTHON      interpreter (default: python)
#   LOCAL       1 = run every prediction sequentially in this shell instead of sbatch
#   MAX_JOBS    SLURM queue ceiling to respect (default 40)
#   POLL        seconds between queue polls (default 180)
#
# A run directory is expected to be named <method>_seed<seed>, e.g. rpr_seed2027, which
# is what scripts/train/train.sh produces; make_main_table.py maps the <method> part to
# the paper's row names.

set -u
: "${RPR_DATA:?set RPR_DATA to the released data tree}"
: "${BOLTZ_HOME:?set BOLTZ_HOME to the Boltz cache holding boltz2_aff.ckpt and mols/}"
: "${RPR_RUNS:?set RPR_RUNS to the directory holding the training runs}"
: "${RPR_EVAL:?set RPR_EVAL to the directory for predictions and tables}"
export RPR_DATA BOLTZ_HOME

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# predict.sh is submitted with sbatch, which runs it from a copy in the scheduler's
# spool directory: it cannot find the checkout from its own path, so hand it over.
RPR_REPO=$(cd "$HERE/../.." && pwd); export RPR_REPO
PY=${PYTHON:-python}
SEED=${SEED:-2027}
LOCAL=${LOCAL:-0}
MAX_JOBS=${MAX_JOBS:-40}
POLL=${POLL:-180}
VAL_SET=target_val_v8
TEST_SETS="target_test_v8 source_test pb_PpI_ba pb_nc_PpI_ba"

VAL_DIR=$RPR_EVAL/val
TEST_DIR=$RPR_EVAL/test
SELECTION=$RPR_EVAL/selection.json
LOG=$RPR_EVAL/pipeline.log
mkdir -p "$VAL_DIR" "$TEST_DIR"
log() { echo "[$(date -u '+%F %T')] $*" | tee -a "$LOG"; }

STAGES=${STAGES:-}
[ $# -gt 0 ] && STAGES="$*"
[ -z "$STAGES" ] && STAGES="1 2 3 4"
has_stage() { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

runs() {
  if [ -n "${RUNS:-}" ]; then
    for r in $RUNS; do echo "$r"; done
    return
  fi
  for d in "$RPR_RUNS"/*/; do
    r=$(basename "$d")
    ls "$d"csv/version_*/checkpoints/*.ckpt >/dev/null 2>&1 && echo "$r"
  done
}

# Submit one prediction, or run it here with LOCAL=1.  Arguments:
#   <job name> <eval set> <output json> [checkpoint]
submit() {
  local name=$1 set=$2 out=$3 ck=${4:-}
  if [ "$LOCAL" = 1 ]; then
    log "    run $name"
    LOGDIR=$RPR_EVAL/logs bash "$HERE/predict.sh" "$set" "$out" "$ck" \
      >>"$RPR_EVAL/logs/$name.out" 2>&1 || log "    FAILED $name (see logs/$name.out)"
  else
    # The cluster's QOS caps queued and running jobs; exceeding it gets the submission
    # rejected with no automatic retry, so wait for a slot rather than fail.
    while [ "$(squeue -h -u "$USER" | wc -l)" -ge "$MAX_JOBS" ]; do sleep 60; done
    sbatch --parsable -J "$name" \
      -o "$RPR_EVAL/logs/%x_%j.out" -e "$RPR_EVAL/logs/%x_%j.err" \
      "$HERE/predict.sh" "$set" "$out" "$ck" >/dev/null
  fi
}

wait_for() {   # wait until no job whose name starts with $1 is left in the queue
  [ "$LOCAL" = 1 ] && return 0
  sleep 120
  while squeue -h -u "$USER" -o '%j' 2>/dev/null | grep -q "^$1"; do sleep "$POLL"; done
}

mkdir -p "$RPR_EVAL/logs"
log "runs: $(runs | tr '\n' ' ')"

# ---- stage 1: wait for training to finish ----------------------------------------
if has_stage 1; then
  if [ "$LOCAL" = 1 ]; then
    log "stage 1 skipped (LOCAL=1: training is assumed finished)"
  else
    log "stage 1 waiting for training jobs to finish"
    while squeue -h -u "$USER" -o '%j' 2>/dev/null | grep -qE "${TRAIN_JOB_PREFIX:-rpr}"; do
      sleep 300
    done
    sleep 60
  fi
  log "stage 1 done; last step reached per run:"
  runs | while read -r R; do
    s=$("$PY" - "$RPR_RUNS/$R" <<'PYEOF' 2>/dev/null || echo 0
import csv, glob, sys
m = 0
for f in glob.glob(sys.argv[1] + '/csv/version_*/metrics.csv'):
    for r in csv.DictReader(open(f)):
        if r.get('step'):
            m = max(m, int(r['step']))
print(m)
PYEOF
)
    echo "    $R $s" | tee -a "$LOG"
  done
fi

# ---- stage 2: predict every retained checkpoint on the full validation set ---------
if has_stage 2; then
  log "stage 2 validation prediction over all retained checkpoints (augmentation off)"
  runs | while read -r R; do
    # last.ckpt is included deliberately.  The appendix's protocol IV selects among
    # retained checkpoints "including the final checkpoint", and for several runs --
    # RPR among them -- the final step exists ONLY as last.ckpt, because save_top_k=3
    # had already evicted its step-named twin.  Excluding it would make the published
    # RPR checkpoint (step 7760) unreachable by this pipeline.  Its step is not in its
    # name, so it is read from the checkpoint's own global_step (~20 s with mmap), and
    # skipped when a step-named checkpoint of the same step is already queued.
    for CK in $(ls "$RPR_RUNS/$R"/csv/version_*/checkpoints/*.ckpt 2>/dev/null); do
      ST=$(basename "$CK" | grep -oE 'step=[0-9]+' | cut -d= -f2)
      if [ -z "$ST" ]; then
        ST=$("$PY" -c "
import sys, torch
d = torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)
print(d.get('global_step', ''))" "$CK" 2>/dev/null)
      fi
      [ -z "$ST" ] && { log "    cannot read a step from $CK, skipping"; continue; }
      O=$VAL_DIR/${R}_s${ST}.json
      [ -s "$O" ] && continue
      submit "vv_${R}_${ST}" "$VAL_SET" "$O" "$CK"
    done
  done
  wait_for 'vv_'
  log "stage 2 done, $(ls "$VAL_DIR"/*.json 2>/dev/null | wc -l) validation prediction file(s)"
fi

# ---- stage 3: protocol IV checkpoint selection ------------------------------------
if has_stage 3; then
  log "stage 3 checkpoint selection (protocol IV)"
  "$PY" "$HERE/select_checkpoint.py" --val-dir "$VAL_DIR" --out "$SELECTION" \
    --scores-out "$RPR_EVAL/selection_scores.json" 2>&1 | tee -a "$LOG"
fi

# ---- stage 4: test prediction and the table ---------------------------------------
if has_stage 4; then
  log "stage 4 test prediction on: $TEST_SETS"
  [ -s "$SELECTION" ] || { log "FATAL: $SELECTION missing; run stage 3 first"; exit 1; }
  runs | while read -r R; do
    ST=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1])).get(sys.argv[2],''))" \
         "$SELECTION" "$R")
    [ -z "$ST" ] && { log "    skipping $R (no selected checkpoint)"; continue; }
    CK=$(ls "$RPR_RUNS/$R"/csv/version_*/checkpoints/*step=${ST}.ckpt 2>/dev/null | head -1)
    if [ -z "$CK" ]; then
      # The selected step may only exist as last.ckpt (see stage 2); accept it when its
      # own global_step matches, rather than silently dropping the run from the table.
      for C in $(ls "$RPR_RUNS/$R"/csv/version_*/checkpoints/last.ckpt 2>/dev/null); do
        G=$("$PY" -c "
import sys, torch
d = torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)
print(d.get('global_step', ''))" "$C" 2>/dev/null)
        [ "$G" = "$ST" ] && { CK=$C; break; }
      done
    fi
    [ -z "$CK" ] && { log "    skipping $R (no checkpoint at step=$ST)"; continue; }
    # The run directory is <method>_seed<seed>; make_main_table.py looks the files up by
    # that name, so keep it in the output file name verbatim.
    for S in $TEST_SETS; do
      O=$TEST_DIR/${R}_${S}.json
      [ -s "$O" ] && continue
      submit "t_${R}_${S}" "$S" "$O" "$CK"
    done
  done
  # theta_0 baseline: the pretrained affinity head, evaluated with no checkpoint at all.
  # It is the first row of Table 3 and needs neither training nor selection.
  for S in $TEST_SETS; do
    O=$TEST_DIR/theta0_${S}.json
    [ -s "$O" ] && continue
    submit "t_theta0_${S}" "$S" "$O"
  done
  wait_for 't_'
  log "stage 4 done, $(ls "$TEST_DIR"/*.json 2>/dev/null | wc -l) test prediction file(s)"

  log "assembling Table 3"
  "$PY" "$HERE/make_main_table.py" --pred-dir "$TEST_DIR" --seed "$SEED" \
    --json-out "$RPR_EVAL/main_table.json" 2>&1 | tee -a "$LOG"
fi

log "pipeline finished"
