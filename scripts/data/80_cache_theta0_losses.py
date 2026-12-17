"""Step 80 -- cache each source sample's affinity loss under the pretrained theta_0.

THIS FILE IS REQUIRED BY RPR.  Without theta0_loss_source_v7.json the objective
silently degrades to absolute group DRO: OnlineGroupDRO falls back to absolute losses
whenever the batch carries no `theta0_loss`, the run reports a normal loss curve, and
nothing distinguishes it from the UR/DRO ablation.

INPUTS
    raw_config  the training Hydra config, e.g. scripts/train/config_aff/config.yaml
    overrides   paths=..., data=source_seq_v7, data.batch_size=1, trainer.devices=1, ...
                +theta0_out=/path/theta0.json   (required)
                +theta0_every=200               (flush interval, default 500)
                +theta0_limit=N                 (optional; derived per shard otherwise)
    $BOLTZ_HOME the Boltz cache holding boltz2_aff.ckpt and mols/
    THETA0_SHARD / THETA0_NSHARD                (set by 80_cache_theta0_losses.sh)

OUTPUTS
    <theta0_out>        {record_id: loss}, written atomically and resumable
    <theta0_out>.ids    the id list of this shard's slice, so step 81 can check coverage

EXPECTED RECORD COUNTS
    16,175 source-train records across 4 shards (~4,044 each).  Step 81 refuses to
    publish unless every one of the 16,175 ids is covered.

WHERE IT RUNS / COST
    One GPU per shard, batch_size 1, eval mode; ~6-10 h per shard, 4 shards.

RUN
    sbatch -p <gpu-partition> -A <account> --array=0-3 \
        scripts/data/80_cache_theta0_losses.sh
    # or directly, one shard:
    THETA0_SHARD=0 THETA0_NSHARD=4 python scripts/data/80_cache_theta0_losses.py \
        scripts/train/config_aff/config.yaml paths=peptide7 data=source_seq_v7 \
        trainer.devices=1 data.batch_size=1 data.num_workers=4 \
        data.samples_per_epoch=20000 \
        +theta0_out=$RPR_WORK/peptide_ft6/theta0_sh/theta0_loss_source_v7_sh0.json \
        +theta0_every=200

WHY IT EXISTS
The source-side objective is stated in the paper as max_g Delta_g with
Delta_g = R_g(theta) - R_g(theta_0), but OnlineGroupDRO falls back to absolute
losses whenever the batch carries no `theta0_loss`, and nothing ever wrote that
field -- so every run so far optimised max_g R_g instead.  The two differ in a way
the analysis makes precise: lowering the absolute worst-group risk can still raise
total source risk, whereas bounding max_g Delta_g bounds degradation under any
family mixture.

Writes {record_id: loss} as JSON, to be passed as DatasetConfig.theta0_loss_path.
Runs once, on one GPU, over the source stream only.
"""
import json
import sys
from pathlib import Path

import hydra
import omegaconf
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from boltz.data.module.trainingv3 import BoltzTrainingDataModule, DataConfig


def main(raw_config: str, args: list) -> None:
    cfg_path = Path(raw_config).absolute()
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(cfg_path.parent), version_base=None):
        raw = compose(config_name=cfg_path.stem, overrides=args)
    # compose() returns a struct-mode DictConfig, which refuses pop(); the two
    # "+"-added keys below are script arguments, not model config, so lift struct
    # mode before taking them out.
    omegaconf.OmegaConf.set_struct(raw, False)
    out = raw.pop("theta0_out", None)
    limit = int(raw.pop("theta0_limit", 10**9))
    # Write every `every` new ids instead of only at the end.  The pass takes hours;
    # a walltime kill used to discard all of it, since the single write was the last
    # statement.  Re-running then resumes from whatever was already on disk.
    every = int(raw.pop("theta0_every", 500))
    if not out:
        raise SystemExit("pass +theta0_out=/path/theta0.json")
    # The data configs interpolate ${paths.mol_dir}.  Resolve while paths is still
    # present, or dropping it below leaves a dangling reference and instantiate dies
    # with InterpolationKeyError for a key that was just removed.
    omegaconf.OmegaConf.resolve(raw)
    raw.pop("paths", None)
    cfg = hydra.utils.instantiate(omegaconf.OmegaConf.create(raw))

    dm = BoltzTrainingDataModule(DataConfig(**cfg["data"]))
    model = cfg["model"]
    pre = cfg.get("pretrained", None)
    if pre:
        print(f"loading theta_0 from {pre}", flush=True)
        model = type(model).load_from_checkpoint(
            pre, map_location="cpu", strict=True, **(model.hparams))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # eval(): the reference risk should not depend on dropout draws.
    model = model.to(dev).eval()
    dm.setup("fit")
    # Sharded pass (THETA0_SHARD/THETA0_NSHARD): the sampler enumerates exactly
    # shard_slice(records), so the limit is that slice's size, taken from the
    # dataset's own record list rather than recomputed outside.  The id list is
    # written beside the output so the merge step can check coverage per shard.
    from boltz.data.sample.sequential import shard_slice
    mine = [str(r.id) for r in shard_slice(dm._train_set.datasets[0].manifest.records)]
    limit = min(limit, len(mine))
    Path(out + ".ids").write_text(json.dumps(mine))
    print(f"shard covers {len(mine)} records; limit {limit}", flush=True)

    losses, seen, stall = {}, 0, 0
    outp = Path(out)
    if outp.exists():
        try:
            losses = {k: float(v) for k, v in json.loads(outp.read_text()).items()}
            print(f"resuming: {len(losses)} ids already cached", flush=True)
        except Exception as e:  # a truncated write from a killed run
            print(f"ignoring unreadable {outp}: {e}", flush=True)

    def flush() -> None:
        tmp = outp.with_suffix(outp.suffix + ".tmp")
        tmp.write_text(json.dumps(losses))
        tmp.replace(outp)          # atomic, so a kill never leaves a partial file

    with torch.no_grad():
        for batch in dm.train_dataloader():
            ids = batch.get("record_id")
            ids = ids if isinstance(ids, (list, tuple)) else [ids]
            if all(i in losses for i in ids):
                # Before this run's first new batch these are the resumed prefix.
                # After it, a long run of repeats means every worker has wrapped
                # around and the remaining ids never load: stop rather than cycle
                # until walltime.
                if seen:
                    stall += 1
                    if stall >= 500:
                        print(f"stalled: 500 repeat batches at {len(losses)}/{limit} ids",
                              flush=True)
                        break
                continue
            stall = 0
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
            out_d = model.training_step(b, 0)
            if out_d is None or not torch.isfinite(out_d):
                continue
            # training_step returns the batch total; with only the affinity weight
            # non-zero it is the affinity loss, averaged over the batch.
            val = float(out_d.detach().cpu())
            for i in ids:
                losses.setdefault(str(i), val)
            seen += 1
            if seen % 200 == 0:
                print(f"  {seen} batches, {len(losses)} ids", flush=True)
            if seen % every == 0:
                flush()
            if len(losses) >= limit:
                break
    flush()
    import statistics as st
    v = list(losses.values())
    print(f"saved {out}: {len(losses)} records, "
          f"loss median {st.median(v):.4f} range {min(v):.4f}-{max(v):.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
