# Third-party notices

## Code

`boltz2_rpr/` is a **modified snapshot** of
[molecularinformatics/Boltz2_affinity](https://github.com/molecularinformatics/Boltz2_affinity)
at commit `bc06a0b`, which is itself a fork of
[jwohlwend/boltz](https://github.com/jwohlwend/boltz) (Boltz-1 / Boltz-2). Both are
MIT-licensed; the upstream license is preserved verbatim at `boltz2_rpr/LICENSE`:

> Copyright (c) 2024 Jeremy Wohlwend, Gabriele Corso, Saro Passaro

We redistribute the fork rather than a patch so that the released pipeline runs as a
unit. Our changes are listed below and the full diff against the upstream commit is at
`patches/rpr_over_upstream.diff`.

### New files (ours)

| File | Purpose |
|---|---|
| `src/boltz/model/loss/group_dro.py` | the RPR objective and the adaptive family-weight update |
| `src/boltz/model/loss/param_anchor.py` | L²-SP and EWC parameter anchors |
| `src/boltz/model/loss/fisher.py` | diagonal Fisher estimation and normalisation |
| `src/boltz/model/loss/distill.py` | output distillation from a frozen copy of the pretrained heads |
| `src/boltz/model/loss/agem.py` | A-GEM episodic memory and gradient projection |
| `src/boltz/data/sample/assay.py` | assay-block sampler (five compounds per assay) |
| `src/boltz/data/sample/family.py`, `family_assay.py`, `sequential.py` | sampler variants used by the ablations |
| `scripts/train/theta0_entry.py` | the one-pass reference-loss cache at θ₀ |
| `scripts/train/fisher_entry.py` | the Fisher estimation pass |
| `scripts/train/config_aff/data/*_v8*.yaml` | one data group per arm of the main table |
| `scripts/train/config_aff/paths/release.yaml` | path group resolving from environment variables |

### Modified upstream files (ours)

| File | Change |
|---|---|
| `src/boltz/model/models/boltz2.py` | construction and training-step integration of all five method terms; the A-GEM projection in `on_before_optimizer_step` |
| `src/boltz/data/module/trainingv3.py` | `group_id` and `theta0_loss` batch fields; per-stream family maps; multi-stream probabilities |
| `src/boltz/model/loss/affinity.py` | `affinity_pointwise()`, the per-record pointwise loss the degradation term is formed from |
| `src/boltz/data/parse/schema.py` | **two upstream defect repairs**: base-36 atom-name indices, and priming the RDKit property cache before the fragment chooser (see docs/DATA.md) |
| `src/boltz/data/msa/mmseqs2.py` | local-database alignment paths |
| `src/boltz/model/layers/pairformer.py`, `modules/transformersv2.py` | activation checkpointing switches |
| `scripts/train/trainv2.py` | `NO_EARLY_STOP`, DDP timeout and seeding hooks |
| `scripts/process/data_collector.py` | consolidation of cached embeddings |

The two defect repairs in `schema.py` are bug fixes against upstream behaviour, not
method changes. Anyone fine-tuning Boltz-2 on ligands above ~100 atoms needs them,
independently of this paper, and they are offered upstream for that reason.

## Data

The released data bundle contains **derived records** — identifiers, standardised
SMILES, protein sequences, log-scale labels, cluster assignments and cached model
features — not copies of the source databases. The underlying databases keep their own
terms:

| Database | Terms |
|---|---|
| [ChEMBL](https://www.ebi.ac.uk/chembl/) (v34, v37) | CC BY-SA 3.0 |
| [BindingDB](https://www.bindingdb.org/) | CC BY 3.0 US |
| [PDBBind](http://www.pdbbind.org.cn/) | academic use, registration required; not redistributed here |
| [PPB-Affinity](https://doi.org/10.1038/s41597-024-04189-w) | as published |
| [PepBenchmark](https://github.com/zhanglab/pepbenchmark) | as published |

Boltz-2's own curated affinity corpus is **not** included and is not public; the paper's
Appendix A.3 documents the attempts to obtain it. The source proxy in this release is
our reconstruction following Boltz-2's published recipe, not Boltz-2's data.

## Model weights

`boltz2_aff.ckpt`, the pretrained Boltz-2 affinity checkpoint every arm starts from, is
distributed by the Boltz authors ([boltz-community](https://huggingface.co/boltz-community))
under their terms and is not redistributed here. The released checkpoints contain the
fine-tuned affinity heads only.
