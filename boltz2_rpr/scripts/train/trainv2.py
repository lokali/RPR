import os
import random
import string
import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Optional

import hydra
import omegaconf
import pytorch_lightning as pl
import torch
import torch.multiprocessing
from omegaconf import OmegaConf, listconfig
from pytorch_lightning import LightningModule
from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger, CSVLogger
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.utilities import rank_zero_only

from boltz.data.module.trainingv3 import BoltzTrainingDataModule, DataConfig
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra


@dataclass
class TrainConfig:
    """Train configuration.

    Attributes
    ----------
    data : DataConfig
        The data configuration.
    model : ModelConfig
        The model configuration.
    output : str
        The output directory.
    trainer : Optional[dict]
        The trainer configuration.
    resume : Optional[str]
        The resume checkpoint.
    pretrained : Optional[str]
        The pretrained model.
    wandb : Optional[dict]
        The wandb configuration.
    disable_checkpoint : bool
        Disable checkpoint.
    matmul_precision : Optional[str]
        The matmul precision.
    find_unused_parameters : Optional[bool]
        Find unused parameters.
    ddp_static_graph : Optional[bool]
        Use static graph for DDP -- required for gradient accumulation with frozen modules
    save_top_k : Optional[int]
        Save top k checkpoints.
    validation_only : bool
        Run validation only.
    debug : bool
        Debug mode.
    strict_loading : bool
        Fail on mismatched checkpoint weights.
    load_confidence_from_trunk: Optional[bool]
        Load pre-trained confidence weights from trunk.
    """

    data: DataConfig
    model: LightningModule
    output: str
    trainer: Optional[dict] = None
    resume: Optional[str] = None
    pretrained: Optional[str] = None
    wandb: Optional[dict] = None
    disable_checkpoint: bool = False
    matmul_precision: Optional[str] = None
    find_unused_parameters: Optional[bool] = False
    ddp_static_graph: Optional[bool] = False
    save_top_k: Optional[int] = 1
    validation_only: bool = False
    debug: bool = False
    strict_loading: bool = True
    load_confidence_from_trunk: Optional[bool] = False


def train(raw_config: str, args: list[str]) -> None:  # noqa: C901, PLR0912, PLR0915
    """Run training.

    Parameters
    ----------
    raw_config : str
        The input yaml configuration.
    args : list[str]
        Any command line overrides.

    """
    config_path = Path(raw_config)
    config_dir = str(config_path.parent.absolute())
    config_name = config_path.stem

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        raw_config = compose(config_name=config_name, overrides=args)

    raw_config = omegaconf.OmegaConf.to_container(raw_config, resolve=True)
    raw_config.pop("paths", None)
    raw_config = omegaconf.OmegaConf.create(raw_config)

    # Instantiate the task
    cfg = hydra.utils.instantiate(raw_config)
    cfg = TrainConfig(**cfg)

    # Set matmul precision
    if cfg.matmul_precision is not None:
        torch.set_float32_matmul_precision(cfg.matmul_precision)

    # Create trainer dict
    trainer = cfg.trainer
    if trainer is None:
        trainer = {}

    # Flip some arguments in debug mode
    devices = trainer.get("devices", 1)

    wandb = cfg.wandb
    if cfg.debug:
        if isinstance(devices, int):
            devices = 1
        elif isinstance(devices, (list, listconfig.ListConfig)):
            devices = [devices[0]]
        trainer["devices"] = devices
        cfg.data.num_workers = 0
        if wandb:
            wandb = None

    # Create objects
    data_config = DataConfig(**cfg.data)
    data_module = BoltzTrainingDataModule(data_config)
    model_module = cfg.model

    if cfg.pretrained and not cfg.resume:
        file_path = cfg.pretrained

        print(f"Loading model from {file_path}")
        model_module = type(model_module).load_from_checkpoint(
            file_path, map_location="cpu", strict=True, **(model_module.hparams)
        )

    # Create checkpoint callback
    callbacks = []
    dirpath = cfg.output
    if not cfg.disable_checkpoint:
        # Determine what metric to monitor based on configuration
        if hasattr(cfg.model, 'affinity_prediction') and cfg.model.affinity_prediction:
            monitor_metric = "val/affinity_pearson"
            monitor_mode = "max"
        elif hasattr(cfg.model, 'validate_structure') and cfg.model.validate_structure:
            monitor_metric = "val/lddt"
            monitor_mode = "max"
        else:
            # Default: just save all
            monitor_metric = None
            monitor_mode = None

        mc = ModelCheckpoint(
            monitor=monitor_metric,
            save_top_k=cfg.save_top_k,
            save_last=True,
            mode=monitor_mode,
            every_n_epochs=1,
        )
        callbacks = [mc]

        # Early stopping on the monitored metric so we don't guess epoch count:
        # train until val/affinity_pearson stops improving, keep the best ckpt.
        # NO_EARLY_STOP=1: early stopping watches the in-training validation signal
        # (200 batches with random pocket augmentation), which is noisy enough to stop
        # different methods anywhere between epoch 4 and 5.5.  That entangles the
        # training budget with the method identity, so it is disabled whenever every
        # arm must run the same number of epochs.
        import os as _os_es
        if monitor_metric is not None and _os_es.environ.get("NO_EARLY_STOP") != "1":
            from pytorch_lightning.callbacks import EarlyStopping
            es_patience = int(getattr(cfg, "es_patience", 8))  # counts val checks (4/epoch)
            callbacks.append(EarlyStopping(
                monitor=monitor_metric, mode=monitor_mode,
                patience=es_patience, min_delta=0.002, check_finite=False,
            ))

    # log wall-clock elapsed seconds per epoch (for training-time plots)
    import time as _time
    class _ElapsedLogger(pl.Callback):
        def on_train_start(self, tr, pm):
            self._t0 = _time.time()
        def on_train_epoch_end(self, tr, pm):
            pm.log("elapsed_s", _time.time() - self._t0, rank_zero_only=True)
    callbacks = list(callbacks) + [_ElapsedLogger()]

    # Create loggers. CSVLogger always on -> <output>/csv/version_*/metrics.csv
    # (train losses, lr, val/affinity_{pearson,r2,mae,rmse}, epoch, step) for plotting.
    loggers = []
    loggers.append(CSVLogger(save_dir=cfg.output, name="csv"))
    if wandb:
        wdb_logger = WandbLogger(
            name=wandb["name"],
            group=wandb["name"],
            save_dir=cfg.output,
            project=wandb["project"],
            # entity=wandb["entity"], ## uncomment when using the wandb api
            log_model=False,
        )
        loggers.append(wdb_logger)
        # Save the config to wandb

        @rank_zero_only
        def save_config_to_wandb() -> None:
            try:
                config_out = Path(wdb_logger.experiment.dir) / "run.yaml"
                with Path.open(config_out, "w") as f:
                    OmegaConf.save(raw_config, f)
                wdb_logger.experiment.save(str(config_out))
            except Exception as e:
                print(f"Warning: Could not save config to wandb: + {e}")

        save_config_to_wandb()

    # Set up trainer
    strategy = "auto"
    if (isinstance(devices, int) and devices > 1) or (
        isinstance(devices, (list, listconfig.ListConfig)) and len(devices) > 1
    ):
        # NCCL collective timeout.  Checkpointing writes multi-GB files to Lustre while
        # the other ranks sit in an allreduce; under filesystem contention this can exceed
        # torch's 30-minute default and take the whole job down.  Override via DDP_TIMEOUT_S.
        _ddp_timeout = timedelta(seconds=int(os.environ.get("DDP_TIMEOUT_S", 1800)))
        strategy = DDPStrategy(find_unused_parameters=cfg.find_unused_parameters, static_graph=cfg.ddp_static_graph,
                               timeout=_ddp_timeout)

    trainer = pl.Trainer(
        default_root_dir=str(dirpath),
        strategy=strategy,
        callbacks=callbacks,
        logger=loggers,
        enable_checkpointing=not cfg.disable_checkpoint,
        reload_dataloaders_every_n_epochs=1,
        **trainer,
    )

    if not cfg.strict_loading:
        model_module.strict_loading = False

    if cfg.validation_only:
        trainer.validate(
            model_module,
            datamodule=data_module,
            ckpt_path=cfg.resume,
        )
    else:
        trainer.fit(
            model_module,
            datamodule=data_module,
            ckpt_path=cfg.resume,
        )


if __name__ == "__main__":
    arg1 = sys.argv[1]
    arg2 = sys.argv[2:]
    train(arg1, arg2)
