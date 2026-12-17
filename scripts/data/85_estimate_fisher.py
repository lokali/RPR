"""Step 85 -- estimate the EWC Fisher diagonal under exactly the training-time configuration.

THIS FILE IS REQUIRED BY THE EWC BASELINE.  Without fisher_v7.pt the penalty has a
uniform diagonal and EWC silently equals L2-SP: the run trains, reports a normal loss
curve, and reproduces the wrong row of the main table.

WHAT THIS STEP DOES
    Runs the affinity head over source-proxy batches with the pretrained theta_0 weights
    and accumulates the squared gradient of the regression loss, giving the diagonal
    Fisher that weights the EWC parameter anchor.  Only trainable parameters are
    covered, which here is the affinity head; the trunk is frozen and never anchored.

    Builds the model and datamodule through the same Hydra config the training entrypoint
    uses, so the featurisation, cropping and affinity loss the Fisher is taken under
    match the ones training will see.  Rebuilding them separately -- which an earlier
    standalone estimator did -- would give a Fisher for a slightly different model than
    the one being anchored, which is why that estimator now only refers here.

    The model is put in train() mode, not eval(): dropout must match training, because
    the Fisher describes the training loss.

    HONEST LABELLING: the paper calls this EWC with a *proxy-estimated* Fisher.  The
    original Fisher would be taken on Boltz-2's own affinity corpus, which is not
    available, so this measures which parameters the reconstructed proxy's affinities
    depend on.

INPUTS
    raw_config  the training Hydra config, e.g. scripts/train/config_aff/config.yaml
    overrides   paths=..., data=source_seq_v7, ...
                +fisher_out=/path/fisher_v7.pt   (required)
                +fisher_batches=2000             (default 2000)
    $BOLTZ_HOME the Boltz cache holding boltz2_aff.ckpt and mols/
    Requires the continual-learning flags to be OFF, which the plain config gives:
    no group_dro, no distill, no anchor.  Otherwise the diagonal is contaminated by a
    penalty term.

OUTPUTS
    <fisher_out>  a dict of CPU tensors, normalised, ready for
                  DatasetConfig / anchor config `fisher_path`.  In the paper's tree:
                  $RPR_WORK/peptide_ft6/fisher_v7.pt

EXPECTED RECORD COUNTS
    <= 2,000 batches over the 16,175 source-train records; the run prints how many
    batches were actually used and what fraction of the diagonal is non-zero.

WHERE IT RUNS / COST
    One GPU, ~3-4 h for 2,000 batches.

RUN
    BOLTZ_HOME=$HOME/.boltz PYTHONPATH=$RPR_RELEASE/boltz2_rpr/src \
    python scripts/data/85_estimate_fisher.py \
        $RPR_RELEASE/boltz2_rpr/scripts/train/config_aff/config.yaml \
        paths=peptide7 data=source_seq_v7 \
        +fisher_out=$RPR_WORK/peptide_ft6/fisher_v7.pt +fisher_batches=2000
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
