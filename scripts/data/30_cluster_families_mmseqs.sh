#!/usr/bin/env bash
#
# 30_cluster_families_mmseqs.sh -- define protein families by 30% identity clustering.
#
# WHAT THIS REPRODUCES
#   <root>/finetune/peptide_ft6/fam/fam_cluster.tsv   6,163 members -> 1,713 families
#   <root>/finetune/peptide_ft6/fam/fam_rep_seq.fasta 1,713 representatives
#   <root>/finetune/peptide_ft6/fam/fam_all_seqs.fasta
#   The only record of the original run is fam/mm.log line 2; this script is that
#   command made re-runnable.  fam_cluster.tsv is the file every downstream step
#   consumes: build_split_final_v7.py, build_split_v8.py and
#   40_split_target_family_disjoint_v8.py all read it as
#   "<representative>\t<member>" and map T#####/S##### member names back to
#   sequences through fam/seqs.json.
#
# INPUT
#   <root>/finetune/peptide_ft6/fam/all.fasta -- 6,163 sequences written by
#   build_fam_fasta.py: every target protein as T#####, then every source protein
#   that owns a usable assay as S#####.  Both domains are clustered together on
#   purpose: a family must be comparable across the two streams for rehearsal to
#   mean anything.
#
# PARAMETERS (verbatim from fam/mm.log line 2)
#   --min-seq-id 0.3   30% sequence identity -- the family threshold of the paper
#   -c 0.5             50% coverage
#   --cov-mode 1       coverage of the target (cluster member) only, so a short
#                      peptide-binding domain can join a long multi-domain protein
#   --threads 8
#
# MMSEQS2 VERSION
#   The original run reports, in fam/mm.log line 4:
#       MMseqs Version: 5d152c612b6ad2a56f657b7a02c127eceaea2a75
#   (a source commit hash rather than a release tag).  The conda environment
#   shipped with this release now carries MMseqs2 18.8cc5c, and clustering is
#   version sensitive: re-running this script on the same all.fasta with 18.8cc5c
#   was measured to give 1,712 families instead of 1,713, with 1,610 of the 1,713
#   clusters identical and about 100 borderline sequences moving between clusters.
#   The published splits are defined on the committed fam_cluster.tsv, so use that
#   file for reproduction and treat a re-run as a sanity check, not a substitute.
#
# USAGE
#   ./30_cluster_families_mmseqs.sh [INPUT_FASTA] [OUT_PREFIX] [TMPDIR]
#     INPUT_FASTA  default <root>/finetune/peptide_ft6/fam/all.fasta
#     OUT_PREFIX   default ./fam_out/fam in the current directory.  It is NOT the
#                  published fam/ directory on purpose: re-running must never
#                  overwrite the committed fam_cluster.tsv the splits are defined
#                  on.  Pass "$ROOT/finetune/peptide_ft6/fam/fam" explicitly if you
#                  really mean to regenerate it in place.
#                  -> ${OUT_PREFIX}_cluster.tsv, ${OUT_PREFIX}_rep_seq.fasta,
#                     ${OUT_PREFIX}_all_seqs.fasta
#     TMPDIR       default <OUT_PREFIX dir>/tmp  (scratch, safe to delete after)
#   Override the binary or the input root with MMSEQS= / ROOT=.
#
# VERIFY
#   ./30_cluster_families_mmseqs.sh "$ROOT/finetune/peptide_ft6/fam/all.fasta" \
#       /tmp/famcheck/fam /tmp/famcheck/tmp
#   sort /tmp/famcheck/fam_cluster.tsv > /tmp/a
#   sort "$ROOT/finetune/peptide_ft6/fam/fam_cluster.tsv" > /tmp/b
#   diff /tmp/a /tmp/b && echo "clusters identical"
#   # expected on the published inputs: 6163 members, 1713 clusters
#   cut -f1 /tmp/famcheck/fam_cluster.tsv | sort -u | wc -l
#
set -euo pipefail

ROOT=${ROOT:-./rpr_work}
P6="$ROOT/finetune/peptide_ft6"
MMSEQS=${MMSEQS:-mmseqs}

IN=${1:-"$P6/fam/all.fasta"}
PREFIX=${2:-"$PWD/fam_out/fam"}
TMP=${3:-"$(dirname "$PREFIX")/tmp"}

command -v "$MMSEQS" >/dev/null 2>&1 || {
  echo "FATAL: mmseqs not found (set MMSEQS=/path/to/mmseqs)" >&2; exit 1; }
[ -s "$IN" ] || { echo "FATAL: input fasta missing or empty: $IN" >&2; exit 1; }

mkdir -p "$(dirname "$PREFIX")" "$TMP"

echo "mmseqs:  $("$MMSEQS" version)"
echo "input:   $IN ($(grep -c '^>' "$IN") sequences)"
echo "output:  ${PREFIX}_cluster.tsv"

# The one command that fam/mm.log records, with its parameters unchanged.
"$MMSEQS" easy-cluster "$IN" "$PREFIX" "$TMP" \
  --min-seq-id 0.3 -c 0.5 --cov-mode 1 --threads "${THREADS:-8}" \
  2>&1 | tee "$(dirname "$PREFIX")/mm.log"

members=$(wc -l < "${PREFIX}_cluster.tsv")
clusters=$(cut -f1 "${PREFIX}_cluster.tsv" | sort -u | wc -l)
echo "clustered $members members into $clusters families"
echo "published reference: 6163 members / 1713 families"
