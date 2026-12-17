#!/bin/bash
# =============================================================================
# Step 01 -- download and verify the raw affinity databases.
#
# WHAT THIS STEP DOES
#   Downloads the ChEMBL SQLite release used by the small-molecule (source) proxy,
#   verifies it byte-for-byte and by SHA-256, and unpacks the .db.  The other three
#   databases are not fetchable by an unattended script (click-through terms or a
#   third-party redistribution); where each one comes from is documented below and
#   the script only checks that it is present.
#
#   Merged from the paper pipeline's download_chembl34.sh + extract_chembl34.sh.
#
# TWO ChEMBL VERSIONS ARE INVOLVED -- THIS IS DELIBERATE, NOT A MISTAKE
#   * Source / small-molecule proxy  : ChEMBL **34** (release 2024-03-28, archive
#     chembl_34_sqlite.tar.gz, sha256 7d40409e...cbd8e7).  This is the archived,
#     checksummed snapshot the proxy of steps 11-13 is built from.
#   * Target / macrocyclic peptides  : ChEMBL **37**.  The peptide stream of
#     steps 02-06 was extracted against a ChEMBL 37 SQLite dump.  Only the derived
#     file (chembl_peptides.json, 86,163 pairs) was archived; the raw 37 dump was
#     deleted after extraction, so it is re-downloaded here on request.
#   The two streams therefore do not share a ChEMBL release.  They are never joined
#   on ChEMBL identifiers -- the only join between them is protein sequence (MMseqs2
#   families, step 30) and standardized ligand SMILES (step 35) -- so the version
#   difference cannot leak a record from one stream into the other.
#
# INPUTS
#   Network access to ftp.ebi.ac.uk; a pre-existing local copy of BindingDB,
#   PDBBind and PPB-Affinity (see below).
#
# OUTPUTS
#   $RAW/chembl_34/chembl_34_sqlite.tar.gz          (4,859,330,198 bytes)
#   $RAW/chembl_34/chembl_34_sqlite.tar.gz.sha256
#   $RAW/chembl_34/chembl_34/chembl_34_sqlite/chembl_34.db   (25,373,446,144 bytes)
#   $RAW/chembl_37/.../chembl_37.db                 (only with --chembl37)
#
# EXPECTED RECORD COUNTS DOWNSTREAM
#   chembl_34.db feeds step 11, which queries 1,313,178 activity rows and writes
#   1,134,902 normalized records over 113,181 assays.
#   chembl_37.db feeds step 02, which scans 3,020,757 activity rows and keeps
#   86,163 peptide pairs over 2,168 proteins.
#
# WHERE THE OTHER THREE DATABASES COME FROM
#   BindingDB     : BindingDB_All.tsv, from the full-database download at
#                   https://www.bindingdb.org/bind/chemsearch/marvin/Download.jsp
#                   ("BindingDB_All_2D" / BindingDB_All.tsv.zip).  The snapshot used
#                   here has file timestamp 2025-03-31, archive 507,585,174 bytes
#                   (sha256 f22cdce2...1cc8593), extracted 6,453,311,375 bytes and
#                   3,005,378 data rows.  Point $BINDINGDB_TSV at the extracted TSV.
#                   Used by step 03 (peptides) and step 13 (small molecules).
#   PDBBind       : not taken from pdbbind.org directly.  The peptide subset is
#                   filtered out of the LigUnity project's released PDBBind table
#                   (train_label_pdbbind_seq.json), which already carries the
#                   protein sequence, the ligand SMILES and pAffinity per complex.
#                   Point $PDBBIND_JSON at that file.  PDBBind's own terms require
#                   per-user registration, so it is not downloaded here, and the
#                   released RPR data bundle contains only derived records.
#   PPB-Affinity  : PPB-Affinity.xlsx from the paper's supplementary release
#                   (Protein-Protein Binding Affinity dataset; 3,032 unique PDB
#                   entries).  Point $PPB_XLSX at the workbook.  Step 05 then
#                   fetches one FASTA per PDB entry from rcsb.org -- login node
#                   only, compute nodes have no outbound network here.
#
# WHERE IT RUNS / COST
#   Login node or a CPU SLURM job.  ~40 min for the 4.5 GB download on a good link,
#   ~15 min to untar, 25 GB of disk for the unpacked ChEMBL 34 database.
#
# RUN
#   RPR_WORK=/path/to/work scripts/data/01_download_databases.sh
#   RPR_WORK=/path/to/work scripts/data/01_download_databases.sh --chembl37
# =============================================================================
set -euo pipefail

# Working tree that holds peptides/ proxy_data/ peptide_ft6/ pepbench/ msa_local/.
# Documented default is the path the paper's run used.
RPR_WORK="${RPR_WORK:-./rpr_work}"
RAW="${RAW:-$RPR_WORK/proxy_data/raw}"

WANT_37=0
for arg in "$@"; do
  case "$arg" in
    --chembl37) WANT_37=1 ;;
    --root=*)   RPR_WORK="${arg#--root=}"; RAW="$RPR_WORK/proxy_data/raw" ;;
    --out=*)    RAW="${arg#--out=}" ;;
    *) echo "unknown argument: $arg" >&2; exit 64 ;;
  esac
done

fetch_chembl () {
  local release="$1" expected_bytes="$2" expected_sha="$3"
  local out="$RAW/chembl_${release}"
  local url="https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_${release}/chembl_${release}_sqlite.tar.gz"
  local archive="$out/chembl_${release}_sqlite.tar.gz"
  mkdir -p "$out"

  echo "Downloading $url"
  curl --fail --location --continue-at - --retry 8 --retry-delay 10 \
    --output "$archive" "$url"

  local actual_bytes
  actual_bytes=$(stat -c %s "$archive")
  if [ -n "$expected_bytes" ] && [ "$actual_bytes" -ne "$expected_bytes" ]; then
    echo "size mismatch: expected $expected_bytes, got $actual_bytes" >&2
    exit 2
  fi
  (
    cd "$out"
    sha256sum "$(basename "$archive")" > "$(basename "$archive").sha256"
  )
  echo "Verified archive: $actual_bytes bytes"
  cat "$archive.sha256"

  # Unpack, re-checking the published digest first.  Both checks are kept: the
  # byte count catches a truncated resume, the digest catches a corrupted one.
  test -s "$archive"
  (
    cd "$out"
    if [ -n "$expected_sha" ]; then
      printf '%s  %s\n' "$expected_sha" "$(basename "$archive")" | sha256sum --check --strict
    fi
    tar --extract --gzip --file "$archive"
  )
  find "$out" -type f -name "chembl_${release}.db" -print
}

# ---- ChEMBL 34: the archived snapshot behind the source proxy (steps 11-13) ----
fetch_chembl 34 4859330198 \
  7d40409e4f31440674a79e26db628015e82b85b056a7d8234efe9c95b6cbd8e7

# ---- ChEMBL 37: the release the target peptide stream (step 02) was built from ----
if [ "$WANT_37" -eq 1 ]; then
  # No size/digest is pinned: the 37 archive was not retained, so the values from
  # the original run cannot be asserted.  Record the ones you get.
  fetch_chembl 37 "" ""
fi

# ---- presence checks for the three databases this script cannot fetch ----
for pair in \
  "BINDINGDB_TSV:BindingDB_All.tsv (bindingdb.org full download)" \
  "PDBBIND_JSON:train_label_pdbbind_seq.json (LigUnity PDBBind table)" \
  "PPB_XLSX:PPB-Affinity.xlsx (PPB-Affinity supplementary release)"
do
  var="${pair%%:*}"; what="${pair#*:}"
  path="${!var:-}"
  if [ -z "$path" ]; then
    echo "NOTE: \$$var unset -- set it to your copy of $what"
  elif [ -s "$path" ]; then
    echo "OK   $var -> $path ($(stat -c %s "$path") bytes)"
  else
    echo "MISSING: \$$var=$path does not exist or is empty ($what)" >&2
    exit 3
  fi
done

echo "step 01 done"
