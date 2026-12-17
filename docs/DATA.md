# Data construction, end to end

This document is the complete recipe behind Table 2 of the paper: two affinity streams
of about twenty thousand protein–ligand pairs each, one of macrocyclic peptides (the
**target**) and one of small molecules (the **source proxy**), both curated from the
same databases with the same conventions, differing only where intended.

Every step is a script in [`../scripts/data/`](../scripts/data/), numbered in
execution order. Each script states its inputs, outputs and expected record counts in
its docstring, and the steps that produce a published artifact accept `--verify` to
diff a regenerated artifact against the released one.

**You do not have to run any of this.** Downloading
[`LokaLi/RPR-data`](https://huggingface.co/datasets/LokaLi/RPR-data) gives you the
output of steps 1–71 directly; see [the skip table](#what-you-can-skip) below. The
pipeline is documented so that the construction is auditable and so that it can be
re-run on new databases, not because reproduction requires it.

---

## The design in one paragraph

Boltz-2's affinity head was fitted on ligands of **at most 50 heavy atoms**, curated
"primarily from ChEMBL and BindingDB". Its curated corpus is not public (see the
paper's Appendix A.3), so we rebuild **both** sides from those same two databases:
the target stream takes everything the same recipe admits **above** that 50-heavy-atom
bound that is actually macrocyclic, and the source proxy follows Boltz-2's recipe
**below** it. Every filter below is either Boltz-2's own, taken verbatim, or a stated
operational rule; none was tuned against results. Where a filter is ours, this document
says so.

---

## Stage A — raw databases

| | Target stream | Source proxy |
|---|---|---|
| ChEMBL | **v37** (SQLite dump) | **v34** (SQLite dump) |
| BindingDB | `BindingDB_All.tsv` | same, minus anything already in ChEMBL |
| PDBBind | yes (affinity + structure) | — |
| PPB-Affinity | yes (affinity + structure) | — |

> **Version note.** The two streams were extracted at different times against
> different ChEMBL releases: the target against v37, the source proxy against v34
> (the paper's appendix states v34 for both). The source proxy's version is the one
> that matters for the comparison with Boltz-2's own curation, since that is the
> stream standing in for Boltz-2's corpus. Both dumps are pinned by SHA-256 in
> `scripts/data/01_download_databases.sh`.

```bash
scripts/data/01_download_databases.sh --out $RPR_WORK/raw
```

PDBBind and PPB-Affinity require manual registration and are **not** downloaded by the
script; it prints where to place them. PepBenchmark (the external evaluation sets) is
step 90.

---

## Stage B — the target stream: macrocyclic peptides

Eight filters, applied in this order. Counts are pairs removed or remaining.

| # | Filter | Rule | Effect | Script |
|---|---|---|---|---|
| 1 | Peptide-like | ≥ 3 amide bonds, 500 ≤ MW ≤ 3000 Da | operational definition (ours) | `02`–`05` |
| 2 | Assay normalisation | values → log₁₀ µM; on conflict Kd > Ki > IC₅₀ > EC₅₀ | Boltz-2's convention | `06` |
| 3 | Deduplication | by (canonical SMILES, protein sequence); records with an experimental structure win ties | — | `06` |
| 4 | **Heavy atoms > 50** | **Boltz-2's bound, inverted**: every target example is outside the range its affinity head was fitted on | 60,964 pairs / 2,769 proteins remain after 1–4 | `15` |
| 5 | Standardisation | the ChEMBL structure-curation pipeline, exactly as Boltz-2's affinity path applies it: strips counterions and co-crystallised fragments, keeps the largest component | −87 (metal or > 7 borons: ¹⁷⁷Lu/¹⁸⁸Re/⁶⁸Ga radiopharmaceuticals), −373 (fall below 50 heavy atoms once counterions are stripped) | `16` |
| 6 | Heavy atoms ≤ 256 | the affinity module's token-cropping capacity | −155 (largest 423 heavy atoms) | `16` |
| 7 | Alignment available | the protein must have a computed MSA | removes nothing: we compute alignments for the whole pool | `15` |
| 8 | **Actually macrocyclic** | largest ring ≥ 12 atoms | **−40,364.** 64 % of the peptide-like pool has a largest ring of 1–7 atoms — a phenyl or a piperidine on a linear peptide. Median ring size after the filter: 23 | `17` |

Result: **19,985** pairs / 844 proteins / 10,442 ligands / 358 families. Removing the
26 pairs that overlap the external benchmarks (step `35`) gives the stream of Table 2:
**19,959 pairs, 837 proteins, 10,419 ligands, 355 families**.

```bash
scripts/data/02_extract_chembl_peptides.py   --db $RPR_WORK/raw/chembl_37/chembl_37.db --out $RPR_WORK/peptides/chembl_peptides.json
scripts/data/03_extract_bindingdb_peptides.py --tsv $RPR_WORK/raw/BindingDB_All.tsv     --out $RPR_WORK/peptides/bindingdb_peptides_full.json
scripts/data/04_extract_pdbbind_peptides.py  --root $RPR_WORK/raw/pdbbind  --out $RPR_WORK/peptides/pdbbind_peptides.json
scripts/data/05_extract_ppb_peptides.py      --root $RPR_WORK/raw/ppb      --out $RPR_WORK/peptides/ppb_peptides.json
scripts/data/06_merge_peptides.py            --in-dir $RPR_WORK/peptides   --out $RPR_WORK/peptides/unified_peptides.json
scripts/data/15_build_manifest_v6.py         --root $RPR_WORK --verify
scripts/data/16_finalize_pool.py             --root $RPR_WORK --verify
scripts/data/17_build_target_stream.py       --root $RPR_WORK --verify
```

### Two upstream defects repaired before any of this works

Both discard ligands **without failing the run** — each logs a traceback, skips the
molecule and reports success — and both are size-dependent, so they hit exactly the
macrocycles this benchmark is about. Fixed in `boltz2_rpr/src/boltz/data/parse/schema.py`:

1. **Atom-name overflow.** Ligand atoms are named `SYMBOL`+index and validated against
   a four-character field; indices run over all atoms including hydrogens, so any
   two-letter element past index 99 overflows. Every ligand here exceeds 100 atoms with
   hydrogens, which rejected **1,209 pairs, 78 % of them chlorinated**. We encode the
   index in base 36 (`CL118` → `CL3A`): the element symbol survives, names stay unique,
   and every other molecule's names are byte-identical.
2. **Missing implicit valences.** Standardisation parses with `sanitize=False` and then
   calls a fragment chooser that needs implicit valences, raising on **1,928 pairs**.
   Priming the property cache (`UpdatePropertyCache(strict=False)`) repairs all of them.

Unfixed, the two would silently remove 5.1 % of the benchmark with a systematic bias
toward halogenated and multi-fragment ligands — invisible in any success/failure count.

---

## Stage C — the source proxy: small molecules

Boltz-2's recipe, applied to the same databases at 0.4 % of its scale (rebuilding the
full corpus would cost > 25,000 GPU-hours of co-folding and ~1 PB of embeddings; see
the paper's Table 9).

| # | Filter | Rule | Script |
|---|---|---|---|
| 1 | Measurement types | Ki, Kd, IC₅₀, XC₅₀, EC₅₀, AC₅₀; `standard_units = nM`; `target_type = SINGLE PROTEIN` | `11`, `13` |
| 2 | Standardisation | ChEMBL standardiser → parent molecule → sanitise | `11` |
| 3 | **Heavy atoms ≤ 50** and no PAINS match | Boltz-2's bound, upright this time | `11` |
| 4 | BindingDB de-overlap | keep only records not already covered by ChEMBL | `13` |
| 5 | **Hit-to-lead assay criteria** (Boltz-2 Appendix A.2.1) | single-protein assays with ≥ 10 measurements, ≥ 10 distinct activity values, unique-to-total ratio > 0.2, activity σ ≥ 0.25 log units | `12`, `19` |
| 6 | Size window | 15 ≤ heavy atoms ≤ 45, exact qualifier (`=`) only | `19` |

Two rules then fix its shape:

- **The assay is the unit, never the pair.** Affinity values are not comparable across
  assays — an IC₅₀ depends on substrate concentration and the Cheng–Prusoff correction
  needs metadata public records rarely carry — so whole assays are drawn and
  within-assay differences supervise the pairwise term. Assays are keyed by
  *measurement type as well as identifier*, since BindingDB's assay id is a DOI and one
  paper routinely reports IC₅₀ and Kᵢ side by side.
- **Breadth-first over shared families, until the sizes match.** Clustering both sides
  at 30 % identity, the target occupies 355 families and only **248** of them yield
  source assays that survive the criteria. Whole assays are drawn breadth-first over
  those 248 (smallest assay first, one per family per round, `random.seed(0)`) until
  the pair count matches the target's: **19,993 against 19,959**, so no result can be
  attributed to one stream carrying more data.

The remaining **107 families (30.1 % of those the target perturbs) cannot be rehearsed
at all** — no small-molecule counterpart in either database passes the filters. That
gap is the premise of the method in quantitative form, and it is why the family weights
exist.

```bash
scripts/data/11_extract_chembl_smallmol_stage1.py --db $RPR_WORK/raw/chembl_34/chembl_34.db --out $RPR_WORK/proxy/normalized/chembl34_stage1.jsonl.gz
scripts/data/13_extract_bindingdb_smallmol_stage1.py --tsv $RPR_WORK/raw/BindingDB_All.tsv --chembl $RPR_WORK/proxy/normalized/chembl34_stage1.jsonl.gz --out $RPR_WORK/proxy/normalized/bindingdb_stage1.jsonl.gz
scripts/data/12_filter_assays.py --in $RPR_WORK/proxy/normalized --out $RPR_WORK/proxy/filtered
scripts/data/19_build_source_stream.py --root $RPR_WORK --verify
```

---

## Stage D — protein families and the splits

Families are **MMseqs2 clusters at 30 % sequence identity**, built over both streams at
once so that the two share a family vocabulary. They are sequence groups, not curated
biological families.

```bash
scripts/data/18_build_family_fasta.py       --root $RPR_WORK          # one FASTA, T%05d + S%05d
scripts/data/30_cluster_families_mmseqs.sh  $RPR_WORK/fam/all.fasta $RPR_WORK/fam/fam
#   mmseqs easy-cluster all.fasta fam tmp --min-seq-id 0.3 -c 0.5 --cov-mode 1 --threads 8
scripts/data/35_identity_audit.py           --root $RPR_WORK --verify  # removes the 26 benchmark overlaps
```

Two different splits, for two different questions:

**Source proxy — ligand blocks** (`36_split_ligand_blocks.py`). Two source records are
linked when they share a ligand; each connected component is assigned whole. The source
test set asks whether the model has *forgotten small molecules*, not whether it
generalises to a new experiment, so 99.7 % of source test records come from assays seen
in training — read that number as retention on unseen compounds of seen assays. Result:
80.9 / 9.5 / 9.5, with **1,909 held-out records** as the retention set of the main table.

**Target — family-disjoint** (`40_split_target_family_disjoint_v8.py`). The target
stream is partitioned by family, so **no target test protein has a family represented
in target training**: **15,516 pairs over 197 families (train) / 2,064 over 90 (val) /
2,379 over 68 (test)**. Three families larger than 8 % of the corpus are held in
training rather than allowed to dominate a held-out set.

The streams share families by construction, and the paper states the consequence
plainly: the source-proxy training stream covers **50 of the 68 target test families**
and 2,205 of the 2,379 target test records, and 57 target test proteins appear in it
with identical sequences. Target test families are unseen *by the target stream*, not
by the model's training as a whole.

> The paper also describes an earlier ligand-block split of the target stream
> (81.7 / 9.0 / 9.4), produced by `36_split_ligand_blocks.py`. The experiments use it
> for the source stream only; the target stream uses the family-disjoint split above.

---

## Stage E — features: alignments, records, embeddings

This is the expensive part. Everything here is **regeneration of model inputs**, not
curation: no record is added or removed.

| Step | What | Cost |
|---|---|---|
| `20_chunk_msa_fasta.py` | split the needs-alignment FASTA into array chunks | seconds |
| `21_run_colabfold_search.sh` | GPU MMseqs2 against a local ColabFold database (UniRef30 + envDB, **1.4 TB**) | 0.46 GPU-h per sequence; 182.9 GPU-h for 396 sequences |
| `50_build_yaml_records.py` | one Boltz YAML per pair: protein + MSA path, ligand SMILES, `affinity: {binder, value, assay_id}` | minutes |
| `60_write_embeddings.sh` | `boltz predict --write_embeddings` (3 recycling steps, 50 sampling steps, 1 sample) | 20 s per complex ⇒ ~400 GPU-h for both streams; **7.2 TB** of uncropped embeddings |
| `70_consolidate.py` | assemble the five required members per record into one tree | minutes (symlinks) |
| `71_make_trainval_manifest.py` | restrict each manifest to train+val | seconds |

Three traps, each of which cost us a full set of runs:

- **`assay_id` must be present in the YAML.** Omit it and the within-assay pairwise loss
  is silently zero — the run trains a different objective and reports no error.
- **`70_consolidate.py` symlinks, never copies.** Each embedding is ~185 MB; copying
  both streams would need another 7 TB. It also *rewrites* (not links) `records/*.json`
  for reused pairs so that `rec["id"]` and every chain's `msa_id` carry the current name.
- **Embeddings are indexed by content**, i.e. by (sequence, SMILES), not by file name,
  so that records regenerated under a new name reuse an existing embedding.

### Two caches the methods need

```bash
scripts/data/80_cache_theta0_losses.sh   # theta0_loss_source_v7.json: the pointwise loss
                                         # of every source record under the pretrained
                                         # model. REQUIRED by RPR -- without it the
                                         # objective silently falls back to absolute
                                         # group DRO, which is the ablation row, not RPR.
scripts/data/85_estimate_fisher.py       # fisher_v7.pt: diagonal Fisher at theta_0 from
                                         # 3,000 source batches, rescaled to mean one.
                                         # REQUIRED by EWC -- without it EWC is L2-SP.
```

Both failure modes are silent, so `scripts/train/train.sh` refuses to start EWC without
a Fisher file, and `group_dro.py` prints `[rpr] first source batch: ... theta0_loss=yes|NO`
on the first source batch of every run. Check that line in your logs.

---

## Stage F — external benchmarks

The two peptide–protein affinity regression sets of
[PepBenchmark](https://github.com/zhanglab/pepbenchmark): **PpI_ba** (1,256 records) and
**nc-PpI_ba** (277). Neither is a macrocycle benchmark; they test transfer, not the
target domain.

```bash
scripts/data/90_prep_pepbench.py      --root $RPR_WORK/pepbench
scripts/data/91_consolidate_pepbench.py PpI_ba nc-PpI_ba
```

The load-bearing line is the label conversion, `6.0 - pAff`, from pAff (−log₁₀ M) to
log₁₀ (IC₅₀/µM). Without it every correlation flips sign.

---

## What you can skip

| Steps | Produces | In the data release? |
|---|---|---|
| 01–06, 11–13 | raw extraction from ChEMBL/BindingDB/PDBBind/PPB | no — redistribute the databases we may not; re-run or trust the manifests |
| 15–19, 30, 35–40 | **manifests, family clusters, both splits** | **yes** — these fix every number in Table 2 |
| 20–21 | **MSAs** (27.3 GB) | **yes** — skips the 1.4 TB database and ~180 GPU-h |
| 50 | **YAML records** | **yes** |
| 60 | uncropped trunk embeddings (7.2 TB) | **no** — regenerate with `60_write_embeddings.sh` (~400 GPU-h) |
| 70–71 | consolidated trees | regenerate in minutes once you have the embeddings |
| 80, 85 | **θ₀ loss cache, Fisher matrix** | **yes** |
| 90–91 | PepBenchmark records | **yes** (YAMLs; embeddings regenerate with step 60) |

So the shortest honest path to the paper's numbers is: download the bundle, assemble the
data root (below), run step 60 on the released YAMLs and MSAs, then train — steps 70–71
are what the assembly script replaces.

## From the download to `$RPR_DATA`

The bundle is organised for downloading: metadata in one directory, per-record features
in two tarballs, MSA tensors deduplicated into a content-hashed store. The configs and
the evaluation scripts want the layout the pipeline ran on. `95_assemble_data_root.py`
converts one into the other with symlinks:

```bash
python scripts/data/95_assemble_data_root.py --bundle /path/to/RPR-data --out $RPR_DATA
```

| In the bundle | In `$RPR_DATA` | Why it moves |
|---|---|---|
| `metadata/*.json`, `*.txt` | the root | the configs and `score.py` resolve them there |
| `metadata/{fam_cluster.tsv,seqs.json,…}` | `fam/` | `score.py`'s family lookup |
| `metadata/{manifest_target_test_v8,…}.json` | `eval_v7/` | the `eval_*` data configs |
| `metadata/manifest_trainval_v8.json` | `v7_consolidated_target/` | beside the stream it indexes |
| `metadata/manifest_trainval_source.json` | `v7_consolidated_source/manifest_trainval.json` | ditto, under the name the config uses |
| `features/{target,source}/{structures,mols,records}` | `v7_consolidated_{target,source}/` | one directory per stream |
| `msa_npz/` + `metadata/msa_npz_index.json` | `v7_consolidated_*/msa/` | 1,088 distinct files expand back to 39,978 per-record names |
| `features/pepbench/<sub>/` | `pepbench/<sub>/consolidated_v7/` | the external-benchmark eval configs |
| `metadata/fam50/` | `exp_p6p8/fam50/` | the 50-family ablation |
| — | `v7_consolidated_*/embeddings/` | created empty: step 60 fills it |

Also created: `eval_v7/empty_split.txt`, the zero-length file the `eval_*` configs point
`split` at so that no record is held out of the prediction pass.

`--verify` re-checks an assembled tree against every path the configs resolve, says which
of them a partial download cannot satisfy, and reports dangling symlinks, which would
otherwise fail much later inside the data loader.
