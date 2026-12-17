"""Estimate the EWC Fisher diagonal under exactly the training-time configuration.

Builds the model and datamodule through the same Hydra config the training entrypoint
uses, so the featurisation, cropping and affinity loss the Fisher is taken under match
the ones training will see.  Rebuilding them separately would give a Fisher for a
slightly different model than the one being anchored.

Usage mirrors trainv2.py:
  python scripts/train/fisher_entry.py config_aff/config.yaml paths=... data=... \
      +fisher_out=/path/fisher.pt +fisher_batches=2000
"""
import sys
from pathlib import Path

import hydra
import omegaconf
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from boltz.data.module.trainingv3 import BoltzTrainingDataModule, DataConfig
from boltz.model.loss.fisher import estimate_fisher_diagonal, normalise_fisher


def main(raw_config: str, args: list) -> None:
    cfg_path = Path(raw_config).absolute()
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(cfg_path.parent), version_base=None):
        raw = compose(config_name=cfg_path.stem, overrides=args)
    # compose() returns a struct-mode DictConfig, which refuses pop(); fisher_out and
    # fisher_batches are script arguments, not model config, so lift struct mode
    # before taking them out.
    omegaconf.OmegaConf.set_struct(raw, False)
    fisher_out = raw.pop("fisher_out", None)
    n_batches = int(raw.pop("fisher_batches", 2000))
    if not fisher_out:
        raise SystemExit("pass +fisher_out=/path/fisher.pt")
    # The data configs interpolate ${paths.mol_dir}.  Resolve while paths is still
    # present, or dropping it below leaves a dangling reference and instantiate dies
    # with InterpolationKeyError for a key that was just removed.
    omegaconf.OmegaConf.resolve(raw)
    raw.pop("paths", None)
    raw = omegaconf.OmegaConf.create(raw)
    cfg = hydra.utils.instantiate(raw)

    data_module = BoltzTrainingDataModule(DataConfig(**cfg["data"]))
    model = cfg["model"]
    pretrained = cfg.get("pretrained", None)
    if pretrained:
        print(f"loading theta_0 from {pretrained}", flush=True)
        model = type(model).load_from_checkpoint(
            pretrained, map_location="cpu", strict=True, **(model.hparams))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).train()          # train() so dropout matches training, as
                                           # the Fisher describes the training loss
    data_module.setup("fit")
    loader = data_module.train_dataloader()

    def loss_fn(m, batch):
        # Use the model's own training_step so the loss is assembled exactly as during
        # training.  Only affinity-head parameters are trainable, and they receive
        # gradient from the affinity term alone, so the other terms in the total do
        # not contaminate the diagonal.  Requires the CL flags to be off, which the
        # plain config gives: no group_dro, no distill, no anchor.
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        return m.training_step(batch, 0)

    print(f"estimating Fisher over <= {n_batches} batches on {dev}", flush=True)
    fisher, used = estimate_fisher_diagonal(model, loader, loss_fn, max_batches=n_batches)
    fisher = normalise_fisher(fisher)
    fisher = {k: v.cpu() for k, v in fisher.items()}
    torch.save(fisher, fisher_out)
    nz = sum(int((v > 0).sum()) for v in fisher.values())
    tot = sum(v.numel() for v in fisher.values())
    print(f"saved {fisher_out}: {len(fisher)} tensors, {tot} params, "
          f"{100*nz/tot:.1f}% non-zero, from {used} batches")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
