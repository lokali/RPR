# Affinity Finetuning

This guide shows how to finetune the Boltz-2 affinity head on your protein-ligand binding affinity data.

## Overview

Affinity finetuning trains only the affinity prediction heads while keeping the structure prediction weights frozen. This requires generating embeddings from the pretrained model first, then training on those embeddings.

## Step 1: Prepare Input Data

Create a directory containing YAML files for each protein-ligand complex you want to train on. Each YAML should include the affinity value:

```yaml
version: 1
sequences:
  - protein:
      id: A
      sequence: EQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA
      msa: path/to/msa.csv
  - ligand:
      id: B
      smiles: CC(=O)Nc1ccc(O)cc1

properties:
  - affinity:
      binder: B
      value: 0.5
```

**Important:** Include pre-computed `msa.csv` files for your proteins to avoid recalculating MSAs through the MSA server or Colab, especially when testing multiple compounds against the same protein.

## Step 2: Generate Embeddings

Run inference with the `--write_embeddings` flag to generate embeddings for all complexes:

```bash
YAML_DIR="/path/to/your/input/yamls"
INFERENCE_DIR="/path/to/inference/results"
DEVICES=1 # number of GPU devices used for inference

boltz predict "$YAML_DIR" \
  --out_dir "$INFERENCE_DIR" \
  --model boltz2 \
  --write_embeddings \
  --devices "$DEVICES" \
  --recycling_steps 5 \
  --sampling_steps 200 \
  --diffusion_samples 5
```

This will generate embeddings and structure predictions for all complexes in `YAML_DIR`.

## Step 3: Consolidate Results

Run the data collector script to consolidate the embeddings and affinity values into a training dataset:

```bash
python scripts/process/data_collector.py "$INFERENCE_DIR" "$YAML_DIR"
```

This consolidates all inference outputs and affinity values from the YAML files into a single training-ready dataset.

## Step 4: Configure Training Paths

Copy the example configuration and update paths:

```bash
cp scripts/train/config_aff/paths/example.yaml scripts/train/config_aff/paths/local.yaml
```

Edit `scripts/train/config_aff/paths/local.yaml` with your paths:

```yaml
pretrained: /path/to/.boltz/boltz2_aff.ckpt
base_dir: /path/to/your/INFERENCE_DIR
mol_dir: /path/to/.boltz/mols
output_dir: /path/to/your/output_dir # output for the fine-tuned results
split_file: /path/to/your/val_names.txt # val_names.text contains the yamls names of the validation set
samples_per_epoch: 500  # Adjust based on your dataset size
```

## Step 5: Run Affinity Finetuning

Launch the training:

```bash
python scripts/train/trainv2.py scripts/train/config_aff/config.yaml
```

The training will:
- Freeze all structure prediction modules (trunk, diffusion, confidence)
- Train only the affinity prediction heads
- Save checkpoints to your specified `output_dir`
- Log metrics to Weights & Biases (if configured)

## Key Points

- **MSA files:** Pre-compute and include MSA files to save time, especially for the same protein with different ligands
- **Embeddings required:** The `--write_embeddings` flag is essential in Step 2
- **Frozen weights:** Only affinity heads are trained; structure prediction weights remain frozen
- **Validation split:** Specify validation complexes in `split_file`
