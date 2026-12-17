"""Affinity-head predictions for one model over one evaluation set, from cached embeddings.

Earlier versions of this pipeline evaluated by re-running `boltz predict` once per model,
which recomputes the trunk and the structure diffusion for every record of every model --
hundreds of GPU-hours for a dozen models x four evaluation sets.  Training never runs the
trunk either: it reads the cached embeddings.  Evaluation therefore reads the same cache
and runs only the affinity head, which additionally keeps the inputs identical to those
seen in training (same cropper, same max_tokens).

Writes {record_id: {pred, pred1, pred2, prob_binary, label, mw, assay_id}} as JSON.

usage:
    python predict.py <config.yaml> <hydra overrides...> +pred_out=/path/preds.json \
        [+pred_limit=N] [+pred_every=N]

The checkpoint is passed through the environment variable PRED_CKPT_ENV (see below);
with no checkpoint the pretrained affinity head (theta_0) is evaluated, which is the
"Pretrained Boltz-2" row of the paper's main table.

Environment variables understood here:
    PRED_CKPT_ENV    checkpoint to load instead of cfg.pretrained
    PRED_USE_KERNELS set to 1 to enable the fused kernels (see note below)
    PRED_BF16        set to 1 to run under bf16 autocast (see note below)
"""
import json
import os
import sys
from pathlib import Path

import hydra
import omegaconf
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from boltz.data.module.trainingv3 import BoltzTrainingDataModule, DataConfig


def is_head_only(path: str) -> bool:
    """True for a checkpoint of the HuggingFace release: affinity tensors, no trunk.

    Reading the whole file would cost a 70 MB-to-4 GB load just to answer the question,
    so the state_dict is read lazily (mmap) and only its key names are inspected.
    """
    if not path or not os.path.exists(path):
        return False
    try:
        obj = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except Exception:
        return False
    sd = obj.get("state_dict") if isinstance(obj, dict) else None
    if not sd:
        return False
    return all(k.startswith("affinity") for k in sd)


def main(raw_config: str, args: list) -> None:
    cfg_path = Path(raw_config).absolute()
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(cfg_path.parent), version_base=None):
        raw = compose(config_name=cfg_path.stem, overrides=args)
    omegaconf.OmegaConf.set_struct(raw, False)
    out = raw.pop("pred_out", None)
    # Checkpoint file names contain "=" (epoch=3-step=1600.ckpt).  Hydra's override
    # syntax reads that second "=" as a second assignment and fails to parse, so the
    # checkpoint travels in an environment variable instead.  PRED_CKPT_ENV takes
    # precedence over a +pred_ckpt= hydra override.
    ckpt = os.environ.get("PRED_CKPT_ENV") or raw.pop("pred_ckpt", None)
    raw.pop("pred_ckpt", None)
    limit = int(raw.pop("pred_limit", 10 ** 9))
    every = int(raw.pop("pred_every", 200))
    if not out:
        raise SystemExit("pass +pred_out=/path/preds.json")
    omegaconf.OmegaConf.resolve(raw)
    raw.pop("paths", None)
    cfg = hydra.utils.instantiate(omegaconf.OmegaConf.create(raw))

    dm = BoltzTrainingDataModule(DataConfig(**cfg["data"]))
    model = cfg["model"]
    # A fine-tuned checkpoint holds only what training saved; the pretrained file is
    # theta_0.  Either way load strict so a key mismatch fails loudly.
    src = ckpt or cfg.get("pretrained", None)
    print(f"loading weights from {src}", flush=True)
    base = cfg.get("pretrained", None)
    if is_head_only(src):
        # A checkpoint from the HuggingFace release: the frozen trunk was stripped out
        # (4.25 GB -> 70 MB), so it cannot be loaded on its own.  Put the public
        # boltz2_aff.ckpt down first and overlay the affinity head, which is exactly
        # what checkpoints/README.md documents.
        print(f"head-only checkpoint: loading the trunk from {base} first", flush=True)
        model = type(model).load_from_checkpoint(base, map_location="cpu", strict=True,
                                                 **(model.hparams))
        head = torch.load(src, map_location="cpu", weights_only=False)["state_dict"]
        res = model.load_state_dict(head, strict=False)
        if res.unexpected_keys:
            raise SystemExit(f"{src}: {len(res.unexpected_keys)} unexpected keys, "
                             f"e.g. {res.unexpected_keys[:3]}")
        trunk_missing = [k for k in res.missing_keys if not k.startswith("affinity")]
        if len(trunk_missing) != len(res.missing_keys):
            raise SystemExit(f"{src}: an affinity tensor is missing from the head")
        print(f"overlaid {len(head)} affinity tensors "
              f"({len(trunk_missing)} trunk tensors kept from {os.path.basename(base)})",
              flush=True)
    else:
        model = type(model).load_from_checkpoint(src, map_location="cpu", strict=True,
                                                 **(model.hparams))
    # eval() would run the confidence head, which only supports batch 1 through the
    # diffusion-sample repeat and is not part of the affinity objective anyway
    model.confidence_prediction = False
    # `boltz predict` runs with use_kernels = not no_kernels (True by default), whereas
    # here the model default of False is kept -- the two paths use different kernel
    # implementations.  Setting PRED_USE_KERNELS=1 aligns this path with inference.
    if os.environ.get("PRED_USE_KERNELS") == "1":
        model.use_kernels = True
        print("use_kernels=True (env override)", flush=True)
    model = model.cuda().eval()
    dm.setup("fit")

    ds = dm._train_set
    recs = ds.datasets[0].manifest.records
    n_total = min(len(recs), limit)
    labels = {r.id: (r.affinity.value if r.affinity else None) for r in recs}
    mws = {r.id: (r.affinity.mw if r.affinity else None) for r in recs}
    assays = {r.id: (r.affinity.assay_id if r.affinity else None) for r in recs}
    print(f"eval set: {len(recs)} records, predicting {n_total}", flush=True)

    ta = model.training_args
    kw = dict(recycling_steps=ta.recycling_steps, num_sampling_steps=ta.sampling_steps,
              multiplicity_diffusion_train=ta.diffusion_multiplicity,
              diffusion_samples=ta.diffusion_samples)
    outp = Path(out)
    preds = {}
    if outp.exists():                      # resume after a walltime kill
        try:
            preds = json.loads(outp.read_text())
            print(f"resuming: {len(preds)} already predicted", flush=True)
        except Exception as e:
            print(f"ignoring unreadable {outp}: {e}", flush=True)

    def flush():
        tmp = outp.with_suffix(outp.suffix + ".tmp")
        tmp.write_text(json.dumps(preds))
        tmp.replace(outp)

    # The Trainer behind `boltz predict` uses precision="bf16-mixed"; this path is plain
    # fp32 by default.  input_embedder sits outside the affinity module's
    # autocast(enabled=False) block, so the numerical precision of that stretch differs
    # between the two paths.  Setting PRED_BF16=1 aligns this path with inference.
    import contextlib
    use_bf16 = os.environ.get("PRED_BF16") == "1"
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
    if use_bf16:
        print("bf16-mixed (env override)", flush=True)
    # The forward pass itself is deterministic -- three calls on one batch agree to
    # eight decimals -- so reproducibility is decided entirely in the data module, which
    # reads this same variable and pins both of the featuriser's generators per record
    # (see trainingv3.py).  Set it for repeatable prediction; unset it for the unseeded
    # behaviour that produced the published prediction files.
    seed_feats = os.environ.get("RPR_FEATS_SEED")
    if seed_feats is not None:
        print(f"deterministic featurisation: RPR_FEATS_SEED={seed_feats}", flush=True)
    seen = 0
    with torch.no_grad(), amp:
        for batch in dm.train_dataloader():
            ids = batch.get("record_id")
            ids = ids if isinstance(ids, (list, tuple)) else [ids]
            rid = str(ids[0])
            if rid in preds:
                continue                    # sequential sampler wrapped around
            b = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
            o = model(feats=b, **kw)
            if "affinity_pred_value1" in o:
                p1 = float(o["affinity_pred_value1"].view(-1)[0])
                p2 = float(o["affinity_pred_value2"].view(-1)[0])
                pv = (p1 + p2) / 2
                pb = float(((o["affinity_probability_binary1"].view(-1)[0]
                             + o["affinity_probability_binary2"].view(-1)[0]) / 2))
            else:
                p1 = p2 = pv = float(o["affinity_pred_value"].view(-1)[0])
                pb = float(o["affinity_probability_binary"].view(-1)[0])
            preds[rid] = {"pred": pv, "pred1": p1, "pred2": p2, "prob_binary": pb,
                          "label": labels.get(rid), "mw": mws.get(rid),
                          "assay_id": assays.get(rid)}
            seen += 1
            if seen % every == 0:
                print(f"  {len(preds)}/{n_total}", flush=True)
                flush()
            if len(preds) >= n_total:
                break
    flush()
    got = [v["pred"] for v in preds.values()]
    print(f"saved {out}: {len(preds)} records, pred range {min(got):.3f}..{max(got):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
