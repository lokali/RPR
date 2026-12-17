#!/bin/bash
# =============================================================================
# Step 21 -- MSA generation with GPU MMseqs2 / colabfold_search, one SLURM array task
#            per FASTA chunk.
#
# WHAT THIS STEP DOES
#   Runs colabfold_search against a local ColabFold database for every protein in both
#   streams that does not already have an alignment, one chunk of sequences per array
#   task.  The a3m files it writes are referenced by path from the YAMLs of step 50;
#   they are never copied into them.
#
# INPUTS
#   $CHUNK_DIR/chunk_$SLURM_ARRAY_TASK_ID.fasta   -- written by step 20
#   $COLABFOLD_DB                                 -- the local ColabFold database
#   $MMSEQS                                       -- the GPU MMseqs2 binary
#
# OUTPUTS
#   $CHUNK_DIR/out_$SLURM_ARRAY_TASK_ID/*.a3m     -- one alignment per query sequence
#
# EXPECTED RECORD COUNTS
#   1,081 sequences need an alignment across both streams (Table "Compute and storage
#   for this study").  At ~20 sequences per chunk that is the 0-19%20 array below plus
#   repeats as further chunks appear; 0.46 GPU-h per sequence, ~500 GPU-h in total,
#   27.3 GB of a3m storage.  Alignment availability removes nothing from either stream:
#   alignments are computed in-house for every protein in the pool.
#
# HOW THE DATABASE WAS BUILT (one-off, 1.4 TB)
#   The ColabFold database is built once, before this step, by the upstream
#   setup_databases.sh that ships with ColabFold, driven by a 32-core / 240 GB / 24 h
#   CPU SLURM job:
#       export PATH=$MSA_LOCAL/mmseqs/bin:$PATH
#       bash setup_databases.sh $MSA_LOCAL/colabfold_db
#   It downloads and indexes uniref30_2302 and colabfold_envdb_202108 (the prebuilt
#   databases that support both CPU and GPU; set MMSEQS_NO_INDEX to skip indexing,
#   GPU=1 for the GPU-capable layout).  The finished database is **1.4 TB** on disk,
#   of which uniref30_2302_db.idx alone is 278 GB.  Plan for ~2 TB free and a day of
#   wall clock; the download is the slow part.
#   In the paper's tree these were msa_local/setup_databases.sh and
#   msa_local/build_db.sh.
#
# RESOURCE REQUIREMENTS -- READ BEFORE CHANGING THE DIRECTIVES BELOW
#   * Partition: a *mid-memory GPU* partition, not the standard GPU one.  In the
#     paper's cluster these nodes have 515 GB of RAM against standard's 257, and
#     uniref30_2302_db.idx is 278 GB -- on a standard node the index cannot stay in
#     page cache and mmseqs sat at 35% of one core, blocked on Lustre.  Requesting
#     200 GB also keeps SLURM from co-scheduling a second chunk on the same node and
#     evicting the index.  Pass your own partition and account with
#     `sbatch -p <partition> -A <account>`; this file leaves both unset on purpose,
#     because #SBATCH cannot expand environment variables.
#   * 1 GPU, 32 CPU cores, 200 GB RAM, 24 h walltime, array concurrency <= 20.
#   * Chunks are ~20 sequences rather than ~110, so a chunk finishes in a fraction of
#     the time and a failure costs proportionally less.
#   * Logs: #SBATCH -o/-e cannot expand variables either, so they are written to
#     logs/ relative to the submission directory.  Override with
#     `sbatch -o /path/msa_%a.out -e /path/msa_%a.err`.
#
# RUN
#   mkdir -p logs
#   export RPR_WORK=/path/to/work
#   export COLABFOLD_DB=$RPR_WORK/msa_local/colabfold_db
#   export MMSEQS=$RPR_WORK/msa_local/mmseqs_gpu/bin/mmseqs
#   sbatch -p <gpu-mid-mem-partition> -A <account> --array=0-19%20 \
#          scripts/data/21_run_colabfold_search.sh
# =============================================================================
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH -t 1-00:00:00
#SBATCH -J rpr_msa
#SBATCH --array=0-19%20
#SBATCH -o logs/msa_%a.out
#SBATCH -e logs/msa_%a.err
export TZ="${TZ:-UTC}"
set -u

RPR_WORK="${RPR_WORK:-./rpr_work}"
CHUNK_DIR="${CHUNK_DIR:-$RPR_WORK/peptide_ft6/v7_msa_chunks}"
MSAL="${MSAL:-$RPR_WORK/msa_local}"
COLABFOLD_DB="${COLABFOLD_DB:-$MSAL/colabfold_db}"
MMSEQS="${MMSEQS:-$MSAL/mmseqs_gpu/bin/mmseqs}"
# colabfold_search lives in its own environment in the paper's cluster.  Override
# COLABFOLD_SEARCH with whatever puts it on your PATH, e.g.
#   COLABFOLD_SEARCH="conda run -n cfsearch colabfold_search"
COLABFOLD_SEARCH="${COLABFOLD_SEARCH:-colabfold_search}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-32}}"

K="${SLURM_ARRAY_TASK_ID:?this script is a SLURM array job; pass --array}"
F="$CHUNK_DIR/chunk_$K.fasta"
[ -f "$F" ] || exit 0
if [ -d "$CHUNK_DIR/out_$K" ] && [ "$(ls "$CHUNK_DIR/out_$K"/*.a3m 2>/dev/null | wc -l)" -gt 0 ]; then
  echo "chunk $K already done"; exit 0
fi
# A partial run leaves out_$K without its tmp/ directory; colabfold_search cannot
# resume from that, so start the chunk over.
if [ -d "$CHUNK_DIR/out_$K" ] && [ ! -d "$CHUNK_DIR/out_$K/tmp" ]; then rm -rf "$CHUNK_DIR/out_$K"; fi
echo "START MSA chunk $K on $(hostname) $(date)"
$COLABFOLD_SEARCH \
  --mmseqs "$MMSEQS" --threads "$THREADS" --gpu 1 --use-env 0 --db-load-mode 0 \
  "$F" "$COLABFOLD_DB" "$CHUNK_DIR/out_$K"
echo "DONE chunk $K: $(ls "$CHUNK_DIR/out_$K"/*.a3m 2>/dev/null | wc -l) a3m $(date)"
