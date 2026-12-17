import os
import csv
import gc
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch._dynamo
from pytorch_lightning import Callback, LightningModule
from torch import Tensor, nn
from torchmetrics import MeanMetric

import boltz.model.layers.initialize as init
from boltz.data import const
from boltz.data.mol import (
    minimum_lddt_symmetry_coords,
)
from boltz.model.layers.pairformer import PairformerModule
from boltz.model.loss.bfactor import bfactor_loss_fn
from boltz.model.loss.confidencev2 import (
    confidence_loss,
)
from boltz.model.loss.distogramv2 import distogram_loss
from boltz.model.loss.affinity import affinity_loss
from boltz.model.modules.affinity import AffinityModule
from boltz.model.modules.confidencev2 import ConfidenceModule
from boltz.model.modules.diffusion_conditioning import DiffusionConditioning
from boltz.model.modules.diffusionv2 import AtomDiffusion
from boltz.model.modules.encodersv2 import RelativePositionEncoder
from boltz.model.modules.trunkv2 import (
    BFactorModule,
    ContactConditioning,
    DistogramModule,
    InputEmbedder,
    MSAModule,
    TemplateModule,
    TemplateV2Module,
)
from boltz.model.optim.ema import EMA
from boltz.model.optim.scheduler import AlphaFoldLRScheduler


class Boltz2(LightningModule):
    """Boltz2 model."""

    def __init__(
        self,
        atom_s: int,
        atom_z: int,
        token_s: int,
        token_z: int,
        num_bins: int,
        training_args: dict[str, Any],
        validation_args: dict[str, Any],
        embedder_args: dict[str, Any],
        msa_args: dict[str, Any],
        pairformer_args: dict[str, Any],
        score_model_args: dict[str, Any],
        diffusion_process_args: dict[str, Any],
        diffusion_loss_args: dict[str, Any],
        confidence_model_args: Optional[dict[str, Any]] = None,
        affinity_model_args: Optional[dict[str, Any]] = None,
        affinity_model_args1: Optional[dict[str, Any]] = None,
        affinity_model_args2: Optional[dict[str, Any]] = None,
        validators: Any = None,
        num_val_datasets: int = 1,
        atom_feature_dim: int = 128,
        template_args: Optional[dict] = None,
        confidence_prediction: bool = True,
        affinity_prediction: bool = False,
        affinity_ensemble: bool = False,
        affinity_mw_correction: bool = True,
        run_trunk_and_structure: bool = True,
        skip_run_structure: bool = False,
        token_level_confidence: bool = True,
        alpha_pae: float = 0.0,
        structure_prediction_training: bool = True,
        validate_structure: bool = True,
        atoms_per_window_queries: int = 32,
        atoms_per_window_keys: int = 128,
        compile_pairformer: bool = False,
        compile_structure: bool = False,
        compile_confidence: bool = False,
        compile_affinity: bool = False,
        compile_msa: bool = False,
        exclude_ions_from_lddt: bool = False,
        ema: bool = False,
        ema_decay: float = 0.999,
        min_dist: float = 2.0,
        max_dist: float = 22.0,
        predict_args: Optional[dict[str, Any]] = None,
        fix_sym_check: bool = False,
        cyclic_pos_enc: bool = False,
        aggregate_distogram: bool = True,
        bond_type_feature: bool = False,
        use_no_atom_char: bool = False,
        no_random_recycling_training: bool = False,
        use_atom_backbone_feat: bool = False,
        use_residue_feats_atoms: bool = False,
        conditioning_cutoff_min: float = 4.0,
        conditioning_cutoff_max: float = 20.0,
        steering_args: Optional[dict] = None,
        use_templates: bool = False,
        compile_templates: bool = False,
        predict_bfactor: bool = False,
        log_loss_every_steps: int = 1,
        checkpoint_diffusion_conditioning: bool = False,
        use_templates_v2: bool = False,
        use_kernels: bool = False,
        affinity_only_finetuning: bool = False,  # NEW: Freeze all except affinity
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["validators"])

        # No random recycling
        self.no_random_recycling_training = no_random_recycling_training
        # Save validate_structure flag
        self.validate_structure = validate_structure
        # Storage for validation predictions (for saving to disk)
        self.validation_predictions = []
        if validate_structure:
            # Late init at setup time
            self.val_group_mapper = {}  # maps a dataset index to a validation group name
            self.validator_mapper = {}  # maps a dataset index to a validator

            # Validators for each dataset keep track of all metrics,
            # compute validation, aggregate results and log
            self.validators = nn.ModuleList(validators)

        self.num_val_datasets = num_val_datasets
        self.log_loss_every_steps = log_loss_every_steps

        # EMA
        self.use_ema = ema
        self.ema_decay = ema_decay

        # Arguments
        self.training_args = training_args
        # ours: online group-DRO over source-proxy groups (Robust Proxy Rehearsal)
        if training_args.get("group_dro", False):
            from boltz.model.loss.group_dro import OnlineGroupDRO
            self.group_dro = OnlineGroupDRO(
                n_source_groups=int(training_args.get("dro_n_source_groups", 1)),
                eta=float(training_args.get("dro_eta", 0.05)),
                lam=float(training_args.get("dro_lambda", 1.0)),
                eps=float(training_args.get("dro_eps", 0.0)),
                ema_decay=float(training_args.get("dro_ema_decay", 0.9)),
            )
        else:
            self.group_dro = None
        # CL baseline: parameter anchoring (L2-SP / EWC). theta0 snapshotted lazily
        # on first train step (after pretrained weights are loaded).
        self.anchor_reg = training_args.get("anchor_reg", None)   # None | "l2sp" | "ewc"
        self.anchor_lambda = float(training_args.get("anchor_lambda", 0.0))
        self._anchor = None
        # CL baseline: LwF output distillation. Teacher snapshotted lazily.
        self.distill = bool(training_args.get("distill", False))
        self.distill_lambda = float(training_args.get("distill_lambda", 1.0))
        self._distiller = None
        # CL baseline: A-GEM gradient projection over a source episodic memory.
        # ours = Group-Robust A-GEM: agem_group -> per-proxy-group memory + project
        # against the WORST-conflicting group (multi-proxy worst-group idea).
        self.agem = bool(training_args.get("agem", False))
        self.agem_group = bool(training_args.get("agem_group", False))
        if self.agem:
            if self.agem_group:
                from boltz.model.loss.agem import GroupAGEMMemory
                self._agem_mem = GroupAGEMMemory(capacity=int(training_args.get("agem_mem", 32)))
            else:
                from boltz.model.loss.agem import AGEMMemory
                self._agem_mem = AGEMMemory(capacity=int(training_args.get("agem_mem", 32)))
        else:
            self._agem_mem = None
        self.validation_args = validation_args
        self.diffusion_loss_args = diffusion_loss_args
        self.predict_args = predict_args
        self.steering_args = steering_args

        # Training metrics
        if validate_structure:
            self.train_confidence_loss_logger = MeanMetric()
            self.train_confidence_loss_dict_logger = nn.ModuleDict()
            for m in [
                "plddt_loss",
                "resolved_loss",
                "pde_loss",
                "pae_loss",
            ]:
                self.train_confidence_loss_dict_logger[m] = MeanMetric()

        self.exclude_ions_from_lddt = exclude_ions_from_lddt

        # Distogram
        self.num_bins = num_bins
        self.min_dist = min_dist
        self.max_dist = max_dist
        self.aggregate_distogram = aggregate_distogram

        # Trunk
        self.is_pairformer_compiled = False
        self.is_msa_compiled = False
        self.is_template_compiled = False

        # Kernels
        self.use_kernels = use_kernels

        # Input embeddings
        full_embedder_args = {
            "atom_s": atom_s,
            "atom_z": atom_z,
            "token_s": token_s,
            "token_z": token_z,
            "atoms_per_window_queries": atoms_per_window_queries,
            "atoms_per_window_keys": atoms_per_window_keys,
            "atom_feature_dim": atom_feature_dim,
            "use_no_atom_char": use_no_atom_char,
            "use_atom_backbone_feat": use_atom_backbone_feat,
            "use_residue_feats_atoms": use_residue_feats_atoms,
            **embedder_args,
        }
        self.input_embedder = InputEmbedder(**full_embedder_args)

        self.s_init = nn.Linear(token_s, token_s, bias=False)
        self.z_init_1 = nn.Linear(token_s, token_z, bias=False)
        self.z_init_2 = nn.Linear(token_s, token_z, bias=False)

        self.rel_pos = RelativePositionEncoder(
            token_z, fix_sym_check=fix_sym_check, cyclic_pos_enc=cyclic_pos_enc
        )

        self.token_bonds = nn.Linear(1, token_z, bias=False)
        self.bond_type_feature = bond_type_feature
        if bond_type_feature:
            self.token_bonds_type = nn.Embedding(len(const.bond_types) + 1, token_z)

        self.contact_conditioning = ContactConditioning(
            token_z=token_z,
            cutoff_min=conditioning_cutoff_min,
            cutoff_max=conditioning_cutoff_max,
        )

        # Normalization layers
        self.s_norm = nn.LayerNorm(token_s)
        self.z_norm = nn.LayerNorm(token_z)

        # Recycling projections
        self.s_recycle = nn.Linear(token_s, token_s, bias=False)
        self.z_recycle = nn.Linear(token_z, token_z, bias=False)
        init.gating_init_(self.s_recycle.weight)
        init.gating_init_(self.z_recycle.weight)

        # Set compile rules
        # Big models hit the default cache limit (8)
        torch._dynamo.config.cache_size_limit = 512  # noqa: SLF001
        torch._dynamo.config.accumulated_cache_size_limit = 512  # noqa: SLF001

        # Pairwise stack
        self.use_templates = use_templates
        if use_templates:
            if use_templates_v2:
                self.template_module = TemplateV2Module(token_z, **template_args)
            else:
                self.template_module = TemplateModule(token_z, **template_args)
            if compile_templates:
                self.is_template_compiled = True
                self.template_module = torch.compile(
                    self.template_module,
                    dynamic=False,
                    fullgraph=False,
                )

        self.msa_module = MSAModule(
            token_z=token_z,
            token_s=token_s,
            **msa_args,
        )
        if compile_msa:
            self.is_msa_compiled = True
            self.msa_module = torch.compile(
                self.msa_module,
                dynamic=False,
                fullgraph=False,
            )
        self.pairformer_module = PairformerModule(token_s, token_z, **pairformer_args)
        if compile_pairformer:
            self.is_pairformer_compiled = True
            self.pairformer_module = torch.compile(
                self.pairformer_module,
                dynamic=False,
                fullgraph=False,
            )

        self.checkpoint_diffusion_conditioning = checkpoint_diffusion_conditioning
        self.diffusion_conditioning = DiffusionConditioning(
            token_s=token_s,
            token_z=token_z,
            atom_s=atom_s,
            atom_z=atom_z,
            atoms_per_window_queries=atoms_per_window_queries,
            atoms_per_window_keys=atoms_per_window_keys,
            atom_encoder_depth=score_model_args["atom_encoder_depth"],
            atom_encoder_heads=score_model_args["atom_encoder_heads"],
            token_transformer_depth=score_model_args["token_transformer_depth"],
            token_transformer_heads=score_model_args["token_transformer_heads"],
            atom_decoder_depth=score_model_args["atom_decoder_depth"],
            atom_decoder_heads=score_model_args["atom_decoder_heads"],
            atom_feature_dim=atom_feature_dim,
            conditioning_transition_layers=score_model_args[
                "conditioning_transition_layers"
            ],
            use_no_atom_char=use_no_atom_char,
            use_atom_backbone_feat=use_atom_backbone_feat,
            use_residue_feats_atoms=use_residue_feats_atoms,
        )

        # Output modules
        self.structure_module = AtomDiffusion(
            score_model_args={
                "token_s": token_s,
                "atom_s": atom_s,
                "atoms_per_window_queries": atoms_per_window_queries,
                "atoms_per_window_keys": atoms_per_window_keys,
                **score_model_args,
            },
            compile_score=compile_structure,
            **diffusion_process_args,
        )
        self.distogram_module = DistogramModule(
            token_z,
            num_bins,
        )
        self.predict_bfactor = predict_bfactor
        if predict_bfactor:
            self.bfactor_module = BFactorModule(token_s, num_bins)

        self.confidence_prediction = confidence_prediction
        self.affinity_prediction = affinity_prediction
        self.affinity_ensemble = affinity_ensemble
        self.affinity_mw_correction = affinity_mw_correction
        self.run_trunk_and_structure = run_trunk_and_structure
        self.skip_run_structure = skip_run_structure
        self.token_level_confidence = token_level_confidence
        self.alpha_pae = alpha_pae
        self.structure_prediction_training = structure_prediction_training

        if self.confidence_prediction:
            self.confidence_module = ConfidenceModule(
                token_s,
                token_z,
                token_level_confidence=token_level_confidence,
                bond_type_feature=bond_type_feature,
                fix_sym_check=fix_sym_check,
                cyclic_pos_enc=cyclic_pos_enc,
                conditioning_cutoff_min=conditioning_cutoff_min,
                conditioning_cutoff_max=conditioning_cutoff_max,
                **confidence_model_args,
            )
            if compile_confidence:
                self.confidence_module = torch.compile(
                    self.confidence_module, dynamic=False, fullgraph=False
                )

        if self.affinity_prediction:
            if self.affinity_ensemble:
                self.affinity_module1 = AffinityModule(
                    token_s,
                    token_z,
                    **affinity_model_args1,
                )
                self.affinity_module2 = AffinityModule(
                    token_s,
                    token_z,
                    **affinity_model_args2,
                )
                if compile_affinity:
                    self.affinity_module1 = torch.compile(
                        self.affinity_module1, dynamic=False, fullgraph=False
                    )
                    self.affinity_module2 = torch.compile(
                        self.affinity_module2, dynamic=False, fullgraph=False
                    )
            else:
                self.affinity_module = AffinityModule(
                    token_s,
                    token_z,
                    **affinity_model_args,
                )
                if compile_affinity:
                    self.affinity_module = torch.compile(
                        self.affinity_module, dynamic=False, fullgraph=False
                    )

        # Remove grad from weights they are not trained for ddp
        if not structure_prediction_training:
            # Determine which modules to keep trainable
            if affinity_only_finetuning:
                # Only affinity module trainable (freeze confidence too)
                trainable_modules = ["affinity_module", "affinity_module1", "affinity_module2"]
            else:
                # Both confidence and affinity trainable (original behavior)
                trainable_modules = ["confidence_module", "affinity_module", "affinity_module1", "affinity_module2"]

            for name, param in self.named_parameters():
                module_name = name.split(".")[0]
                if (
                    module_name not in trainable_modules
                    and "out_token_feat_update" not in name
                ):
                    param.requires_grad = False
            # Set frozen modules to eval mode for correct dropout/norm behavior
            for module_name, module in self.named_children():
                if module_name not in trainable_modules:
                    module.eval()

    def setup(self, stage: str) -> None:
        """Set the model for training, validation and inference."""
        if stage == "predict" and not (
            torch.cuda.is_available()
            and torch.cuda.get_device_properties(torch.device("cuda")).major >= 8.0  # noqa: PLR2004
        ):
            self.use_kernels = False

        if (
            stage != "predict"
            and hasattr(self.trainer, "datamodule")
            and self.trainer.datamodule
            and self.validate_structure
        ):
            self.val_group_mapper.update(self.trainer.datamodule.val_group_mapper)

            l1 = len(self.val_group_mapper)
            l2 = self.num_val_datasets
            msg = (
                f"Number of validation datasets num_val_datasets={l2} "
                f"does not match the number of val_group_mapper entries={l1}."
            )
            assert l1 == l2, msg

            # Map an index to a validator, and double check val names
            # match from datamodule
            all_validator_names = []
            for validator in self.validators:
                for val_name in validator.val_names:
                    msg = f"Validator {val_name} duplicated in validators."
                    assert val_name not in all_validator_names, msg
                    all_validator_names.append(val_name)
                    for val_idx, val_group in self.val_group_mapper.items():
                        if val_name == val_group["label"]:
                            self.validator_mapper[val_idx] = validator

            msg = "Mismatch between validator names and val_group_mapper values."
            assert set(all_validator_names) == {
                x["label"] for x in self.val_group_mapper.values()
            }, msg

    def forward(
        self,
        feats: dict[str, Tensor],
        recycling_steps: int = 0,
        num_sampling_steps: Optional[int] = None,
        multiplicity_diffusion_train: int = 1,
        diffusion_samples: int = 1,
        max_parallel_samples: Optional[int] = None,
        run_confidence_sequentially: bool = False,
    ) -> dict[str, Tensor]:
        with torch.set_grad_enabled(
            self.training and self.structure_prediction_training
        ):
            # The affinity block moved into _affinity_forward, so the trunk's z has to
            # be handed over explicitly.  None means the trunk did not run (affinity-only
            # training reads cached embeddings instead).
            z = None
            s_inputs = self.input_embedder(feats)

            # Initialize the sequence embeddings
            s_init = self.s_init(s_inputs)

            # Initialize pairwise embeddings
            z_init = (
                self.z_init_1(s_inputs)[:, :, None]
                + self.z_init_2(s_inputs)[:, None, :]
            )
            relative_position_encoding = self.rel_pos(feats)
            z_init = z_init + relative_position_encoding
            z_init = z_init + self.token_bonds(feats["token_bonds"].float())
            if self.bond_type_feature:
                z_init = z_init + self.token_bonds_type(feats["type_bonds"].long())
            z_init = z_init + self.contact_conditioning(feats)

            # Perform rounds of the pairwise stack
            s = torch.zeros_like(s_init)
            z = torch.zeros_like(z_init)

            # Compute pairwise mask
            mask = feats["token_pad_mask"].float()
            pair_mask = mask[:, :, None] * mask[:, None, :]
            if self.run_trunk_and_structure:
                for i in range(recycling_steps + 1):
                    with torch.set_grad_enabled(
                        self.training
                        and self.structure_prediction_training
                        and (i == recycling_steps)
                    ):
                        # Issue with unused parameters in autocast
                        if (
                            self.training
                            and (i == recycling_steps)
                            and torch.is_autocast_enabled()
                        ):
                            torch.clear_autocast_cache()

                        # Apply recycling
                        s = s_init + self.s_recycle(self.s_norm(s))
                        z = z_init + self.z_recycle(self.z_norm(z))

                        # Compute pairwise stack
                        if self.use_templates:
                            if self.is_template_compiled and not self.training:
                                template_module = self.template_module._orig_mod  # noqa: SLF001
                            else:
                                template_module = self.template_module

                            z = z + template_module(
                                z, feats, pair_mask, use_kernels=self.use_kernels
                            )

                        if self.is_msa_compiled and not self.training:
                            msa_module = self.msa_module._orig_mod  # noqa: SLF001
                        else:
                            msa_module = self.msa_module

                        z = z + msa_module(
                            z, s_inputs, feats, use_kernels=self.use_kernels
                        )

                        # Revert to uncompiled version for validation
                        if self.is_pairformer_compiled and not self.training:
                            pairformer_module = self.pairformer_module._orig_mod  # noqa: SLF001
                        else:
                            pairformer_module = self.pairformer_module

                        s, z = pairformer_module(
                            s,
                            z,
                            mask=mask,
                            pair_mask=pair_mask,
                            use_kernels=self.use_kernels,
                        )

            pdistogram = self.distogram_module(z)
            dict_out = {
                "pdistogram": pdistogram,
                "s": s,
                "z": z,
            }

            if (
                self.run_trunk_and_structure
                and ((not self.training) or self.confidence_prediction)
                and (not self.skip_run_structure)
            ):
                if self.checkpoint_diffusion_conditioning and self.training:
                    # TODO decide whether this should be with bf16 or not
                    q, c, to_keys, atom_enc_bias, atom_dec_bias, token_trans_bias = (
                        torch.utils.checkpoint.checkpoint(
                            self.diffusion_conditioning,
                            s,
                            z,
                            relative_position_encoding,
                            feats,
                        )
                    )
                else:
                    q, c, to_keys, atom_enc_bias, atom_dec_bias, token_trans_bias = (
                        self.diffusion_conditioning(
                            s_trunk=s,
                            z_trunk=z,
                            relative_position_encoding=relative_position_encoding,
                            feats=feats,
                        )
                    )
                diffusion_conditioning = {
                    "q": q,
                    "c": c,
                    "to_keys": to_keys,
                    "atom_enc_bias": atom_enc_bias,
                    "atom_dec_bias": atom_dec_bias,
                    "token_trans_bias": token_trans_bias,
                }

                with torch.autocast("cuda", enabled=False):
                    struct_out = self.structure_module.sample(
                        s_trunk=s.float(),
                        s_inputs=s_inputs.float(),
                        feats=feats,
                        num_sampling_steps=num_sampling_steps,
                        atom_mask=feats["atom_pad_mask"].float(),
                        multiplicity=diffusion_samples,
                        max_parallel_samples=max_parallel_samples,
                        steering_args=self.steering_args,
                        diffusion_conditioning=diffusion_conditioning,
                    )
                    dict_out.update(struct_out)

                if self.predict_bfactor:
                    pbfactor = self.bfactor_module(s)
                    dict_out["pbfactor"] = pbfactor

            if self.training and self.confidence_prediction:
                assert len(feats["coords"].shape) == 4
                assert feats["coords"].shape[1] == 1, (
                    "Only one conformation is supported for confidence"
                )

            # Compute structure module
            if self.training and self.structure_prediction_training:
                atom_coords = feats["coords"]
                B, K, L = atom_coords.shape[0:3]
                assert K in (
                    multiplicity_diffusion_train,
                    1,
                )  # TODO make check somewhere else, expand to m % N == 0, m > N
                atom_coords = atom_coords.reshape(B * K, L, 3)
                atom_coords = atom_coords.repeat_interleave(
                    multiplicity_diffusion_train // K, 0
                )
                feats["coords"] = atom_coords  # (multiplicity, L, 3)
                assert len(feats["coords"].shape) == 3

                with torch.autocast("cuda", enabled=False):
                    struct_out = self.structure_module(
                        s_trunk=s.float(),
                        s_inputs=s_inputs.float(),
                        feats=feats,
                        multiplicity=multiplicity_diffusion_train,
                        diffusion_conditioning=diffusion_conditioning,
                    )
                    dict_out.update(struct_out)

            elif self.training:
                feats["coords"] = feats["coords"].squeeze(1)
                assert len(feats["coords"].shape) == 3

        # The confidence head is kept so the checkpoint loads with strict=True, but its
        # forward is skipped when its loss weight is 0: the output is multiplied by
        # zero into the total, so running it only costs time -- and it is the one place
        # that breaks at batch_size > 1, where x_pred is repeat_interleaved to
        # 2*batch while is_same_chain stays at batch (confidencev2.py:291).  Since
        # batch_size > 1 is what lets the within-assay difference loss form any pair at
        # all, the forward has to go.
        _skip_conf = (self.training
                      and float(self.training_args.get("confidence_loss_weight", 0.0)) == 0.0)
        if self.confidence_prediction and not _skip_conf:
            dict_out.update(
                self.confidence_module(
                    s_inputs=s_inputs.detach(),
                    s=s.detach(),
                    z=z.detach(),
                    x_pred=(
                        dict_out["sample_atom_coords"].detach()
                        if not self.skip_run_structure
                        else feats["coords"].repeat_interleave(diffusion_samples, 0)
                    ),
                    feats=feats,
                    pred_distogram_logits=(
                        dict_out["pdistogram"][
                            :, :, :, 0
                        ].detach()  # TODO only implemented for 1 distogram
                    ),
                    multiplicity=diffusion_samples,
                    run_sequentially=run_confidence_sequentially,
                    use_kernels=self.use_kernels,
                )
            )

        if self.affinity_prediction:
            B = int(feats["token_pad_mask"].shape[0])
            if B == 1 or os.environ.get("BOLTZ_AFF_NOLOOP"):
                self._affinity_forward(feats, dict_out, z_trunk=z)
            else:
                # The affinity path below was written for batch size 1: it crops z,
                # builds the receptor/ligand masks and applies the MW correction from
                # element [0] only, so at batch_size=5 four of five records were scored
                # with another record's token crop and masks.  Run it per record on
                # batch-sliced inputs and concatenate; losses (incl. pairwise) still see
                # the whole batch.
                def _sl(v, i):
                    if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B:
                        return v[i:i + 1]
                    if isinstance(v, (list, tuple)) and len(v) == B:
                        return v[i:i + 1]
                    return v
                before = set(dict_out)
                parts = []
                for i in range(B):
                    fi = {k: _sl(v, i) for k, v in feats.items()}
                    di = {k: _sl(v, i) for k, v in dict_out.items()}
                    self._affinity_forward(fi, di, z_trunk=_sl(z, i))
                    parts.append({k: v for k, v in di.items() if k not in before})
                for k in parts[0]:
                    dict_out[k] = torch.cat([p[k] for p in parts], dim=0)

        return dict_out

    def _affinity_forward(self, feats: dict[str, Tensor], dict_out: dict[str, Tensor],
                          z_trunk: Optional[Tensor] = None) -> dict[str, Tensor]:
        """Affinity head (+ LwF teacher) for ONE record; writes its outputs into dict_out.

        Every tensor below is indexed at [0] (crop indices, pad/receptor/ligand masks,
        MW), so callers must pass batch-size-1 feats; forward() loops otherwise.
        """
        if not self.run_trunk_and_structure:
            if "precomputed_z" not in feats:
                msg = (
                    "Affinity-only training requires precomputed embeddings. "
                    "Either:\n"
                    "1. Provide 'precomputed_z' in your data "
                    "(set embeddings_dir in config), OR\n"
                    "2. Set 'run_trunk_and_structure: true' to compute embeddings "
                    "on-the-fly (slower because it runs every epoch)"
                )
                raise ValueError(msg)

            # Use precomputed embeddings
            z_precomputed = feats["precomputed_z"].to(dict_out["z"].device)

            # Handle different precomputed_z shapes:
            # Expected: [B, N, N, C]
            if z_precomputed.ndim == 5:
                # Squeeze out the extra dimension: [B, 1, N, N, C]
                z_precomputed = z_precomputed.squeeze(1)
            elif z_precomputed.ndim != 4:
                raise ValueError(
                    f"Unexpected precomputed_z shape: {z_precomputed.shape}."
                    f"Expected [B, N, N, C] or [B, 1, N, N, C]."
                )

            # Crop precomputed_z to match affinity-cropped tokens
            # The token_idx field is preserved after cropping
            pad_mask = feats["token_pad_mask"][0].bool()
            n_current_tokens = pad_mask.sum().item()
            z_size = z_precomputed.shape[1]  # Now gets N from [B, N, N, C]

            if z_size != n_current_tokens and "original_token_indices" in feats:
                # Cropping needed: extract subset from precomputed_z and handle padding
                # Training uses padding (pad_to_max_tokens=True), validation doesn't
                original_indices = feats["original_token_indices"][0]  # [max_tokens] or [n_tokens]
                actual_indices = original_indices[pad_mask]  # [n_current_tokens] - token_idx values

                max_idx = actual_indices.max().item() if len(actual_indices) > 0 else -1
                min_idx = actual_indices.min().item() if len(actual_indices) > 0 else -1

                if max_idx >= z_size:
                    raise ValueError(
                        f"Token index out of bounds during affinity cropping:\n"
                        f"  - Ensure NO cropper is used during embedding generation\n"
                    )

                # Check if feats are padded
                max_tokens = len(original_indices)
                if max_tokens > n_current_tokens:
                    # Feats are PADDED (training mode pad_to_max_tokens=True)
                    # Create z at padded size to match feats dimensions
                    B, C = z_precomputed.shape[0], z_precomputed.shape[-1]
                    z = torch.zeros(
                        (B, max_tokens, max_tokens, C),
                        device=z_precomputed.device,
                        dtype=z_precomputed.dtype,
                    )

                    # Extract cropped subset from precomputed_z
                    z_cropped = z_precomputed[:, actual_indices, :, :][:, :, actual_indices, :] # shape: [B, n_current_tokens, n_current_tokens, C]

                    # Place cropped values at correct positions in padded tensor where pad_mask is True
                    pad_indices = torch.where(pad_mask)[0]
                    for b in range(B):
                        z[b, pad_indices[:, None], pad_indices[None, :], :] = z_cropped[b]
                else:
                    # Feats are not padded (validation mode) and directly crop z to match the cropped feature size
                    z = z_precomputed[:, actual_indices, :, :]  # Crop rows
                    z = z[:, :, actual_indices, :]  # Crop columns
            elif z_size == n_current_tokens:
                # The cropper removed nothing, so the precomputed z already covers
                # every token -- but feats may still be padded to max_tokens, and
                # cross_pair_mask below is built at the padded width.  Returning z
                # unpadded here is what made a 101-token source complex fail with
                # "tensor a (101) must match tensor b (512)".  Target macrocycles
                # almost always exceed max_tokens and get cropped, which is why the
                # padded branch above was the only one ever exercised.
                pad_len = feats["token_pad_mask"].shape[-1]
                if pad_len > n_current_tokens:
                    B, C = z_precomputed.shape[0], z_precomputed.shape[-1]
                    z = torch.zeros(
                        (B, pad_len, pad_len, C),
                        device=z_precomputed.device,
                        dtype=z_precomputed.dtype,
                    )
                    pad_indices = torch.where(pad_mask)[0]
                    for b in range(B):
                        z[b, pad_indices[:, None], pad_indices[None, :], :] = z_precomputed[b]
                else:
                    z = z_precomputed
            else:
                # No original_token_indices available here
                z = z_precomputed

        else:
            # full inference (`boltz predict`): the trunk ran, so use its pairwise
            # embedding.  Extracting this block into a method dropped that binding and
            # every predict run died with "local variable 'z' referenced before
            # assignment"; training was unaffected because it takes the branch above.
            if z_trunk is None:
                raise ValueError("affinity head needs either precomputed_z or the trunk's z")
            z = z_trunk

        pad_token_mask = feats["token_pad_mask"][0]
        rec_mask = feats["mol_type"][0] == 0
        rec_mask = rec_mask * pad_token_mask
        lig_mask = feats["affinity_token_mask"][0].to(torch.bool)
        lig_mask = lig_mask * pad_token_mask
        cross_pair_mask = (
            lig_mask[:, None] * rec_mask[None, :]
            + rec_mask[:, None] * lig_mask[None, :]
            + lig_mask[:, None] * lig_mask[None, :]
        )
        z_affinity = z * cross_pair_mask[None, :, :, None]

        # Get coordinates for affinity prediction
        if "sample_atom_coords" in dict_out:
            # Use predicted structures from diffusion
            argsort = torch.argsort(dict_out["iptm"], descending=True)
            best_idx = argsort[0].item()
            coords_affinity = dict_out["sample_atom_coords"].detach()[best_idx][None, None]
        else:
            # Use input coordinates when structure prediction is skipped
            # feats["coords"] already has shape (B, 1, N, 3) during validation
            coords_affinity = feats["coords"]

        s_inputs = self.input_embedder(feats, affinity=True)

        with torch.autocast("cuda", enabled=False):
            if self.affinity_ensemble:
                dict_out_affinity1 = self.affinity_module1(
                    s_inputs=s_inputs.detach(),
                    z=z_affinity.detach(),
                    x_pred=coords_affinity,
                    feats=feats,
                    multiplicity=1,
                    use_kernels=self.use_kernels,
                )

                dict_out_affinity1["affinity_probability_binary"] = (
                    torch.nn.functional.sigmoid(
                        dict_out_affinity1["affinity_logits_binary"]
                    )
                )
                dict_out_affinity2 = self.affinity_module2(
                    s_inputs=s_inputs.detach(),
                    z=z_affinity.detach(),
                    x_pred=coords_affinity,
                    feats=feats,
                    multiplicity=1,
                    use_kernels=self.use_kernels,
                )
                dict_out_affinity2["affinity_probability_binary"] = (
                    torch.nn.functional.sigmoid(
                        dict_out_affinity2["affinity_logits_binary"]
                    )
                )

                dict_out_affinity_ensemble = {
                    "affinity_pred_value": (
                        dict_out_affinity1["affinity_pred_value"]
                        + dict_out_affinity2["affinity_pred_value"]
                    )
                    / 2,
                    "affinity_probability_binary": (
                        dict_out_affinity1["affinity_probability_binary"]
                        + dict_out_affinity2["affinity_probability_binary"]
                    )
                    / 2,
                }
                # Add logits for loss computation
                dict_out_affinity1 = {
                    "affinity_pred_value1": dict_out_affinity1[
                        "affinity_pred_value"
                    ],
                    "affinity_probability_binary1": dict_out_affinity1[
                        "affinity_probability_binary"
                    ],
                    "affinity_logits_binary1": dict_out_affinity1["affinity_logits_binary"],
                }
                dict_out_affinity2 = {
                    "affinity_pred_value2": dict_out_affinity2[
                        "affinity_pred_value"
                    ],
                    "affinity_probability_binary2": dict_out_affinity2[
                        "affinity_probability_binary"
                    ],
                    "affinity_logits_binary2": dict_out_affinity2["affinity_logits_binary"],
                }
                if self.affinity_mw_correction:
                    model_coef = 1.03525938
                    mw_coef = -0.59992683
                    bias = 2.83288489
                    mw = feats["affinity_mw"][0] ** 0.3
                    dict_out_affinity_ensemble["affinity_pred_value"] = (
                        model_coef
                        * dict_out_affinity_ensemble["affinity_pred_value"]
                        + mw_coef * mw
                        + bias
                    )

                dict_out.update(dict_out_affinity_ensemble)
                dict_out.update(dict_out_affinity1)
                dict_out.update(dict_out_affinity2)
            # Save affinity logits for loss computation single mode
            else:
                dict_out_affinity = self.affinity_module(
                    s_inputs=s_inputs.detach(),
                    z=z_affinity.detach(),
                    x_pred=coords_affinity,
                    feats=feats,
                    multiplicity=1,
                    use_kernels=self.use_kernels,
                )
                dict_out.update(
                    {
                        "affinity_pred_value": dict_out_affinity[
                            "affinity_pred_value"
                        ],
                        "affinity_logits_binary": dict_out_affinity[
                            "affinity_logits_binary"
                        ],  # Save logits for loss
                        "affinity_probability_binary": torch.nn.functional.sigmoid(
                            dict_out_affinity["affinity_logits_binary"]
                        ),
                    }
                )

        # CL baseline (LwF): teacher predictions on the SAME inputs, for the
        # output-distillation loss. Lazily snapshot teacher after weights load.
        if self.distill and self.training:
            if self._distiller is None:
                from boltz.model.loss.distill import OutputDistiller
                self._distiller = OutputDistiller(lam=self.distill_lambda)
            if not self._distiller.ready:
                self._distiller.snapshot(self)
            with torch.autocast("cuda", enabled=False):
                t1, t2 = self._distiller.teacher_pred(
                    self.affinity_ensemble,
                    s_inputs=s_inputs.detach(), z=z_affinity.detach(),
                    x_pred=coords_affinity, feats=feats,
                    use_kernels=self.use_kernels,
                )
            if self.affinity_ensemble:
                dict_out["affinity_pred_teacher1"] = t1
                dict_out["affinity_pred_teacher2"] = t2
            else:
                dict_out["affinity_pred_teacher"] = t1

        return dict_out

    def get_true_coordinates(
        self,
        batch: dict[str, Tensor],
        out: dict[str, Tensor],
        diffusion_samples: int,
        symmetry_correction: bool,
        expand_to_diffusion_samples: bool = True,
    ):
        if symmetry_correction:
            msg = "expand_to_diffusion_samples must be true for symmetry correction."
            assert expand_to_diffusion_samples, msg

        return_dict = {}

        assert batch["coords"].shape[0] == 1, (
            f"Validation is not supported for batch sizes={batch['coords'].shape[0]}"
        )

        if symmetry_correction:
            true_coords = []
            true_coords_resolved_mask = []
            for idx in range(batch["token_index"].shape[0]):
                for rep in range(diffusion_samples):
                    i = idx * diffusion_samples + rep
                    best_true_coords, best_true_coords_resolved_mask = (
                        minimum_lddt_symmetry_coords(
                            coords=out["sample_atom_coords"][i : i + 1],
                            feats=batch,
                            index_batch=idx,
                        )
                    )
                    true_coords.append(best_true_coords)
                    true_coords_resolved_mask.append(best_true_coords_resolved_mask)

            true_coords = torch.cat(true_coords, dim=0)
            true_coords_resolved_mask = torch.cat(true_coords_resolved_mask, dim=0)
            true_coords = true_coords.unsqueeze(1)

            true_coords_resolved_mask = true_coords_resolved_mask

            return_dict["true_coords"] = true_coords
            return_dict["true_coords_resolved_mask"] = true_coords_resolved_mask
            return_dict["rmsds"] = 0
            return_dict["best_rmsd_recall"] = 0

        else:
            # Handle both [B, K, L, 3] and [B, L, 3] coordinate formats
            if len(batch["coords"].shape) == 4:
                # Format: [B, K, L, 3] - has conformer dimension
                K, L = batch["coords"].shape[1:3]
            else:
                # Format: [B, L, 3] - no conformer dimension (affinity-only training stage)
                K = 1
                L = batch["coords"].shape[1]
                # Add conformer dimension for consistency
                batch["coords"] = batch["coords"].unsqueeze(1)  # [B, L, 3] -> [B, 1, L, 3]

            true_coords_resolved_mask = batch["atom_resolved_mask"]
            true_coords = batch["coords"].squeeze(0)
            if expand_to_diffusion_samples:
                true_coords = true_coords.repeat((diffusion_samples, 1, 1)).reshape(
                    diffusion_samples, K, L, 3
                )

                true_coords_resolved_mask = true_coords_resolved_mask.repeat_interleave(
                    diffusion_samples, dim=0
                )  # since all masks are the same across conformers and diffusion samples, can just repeat S times
            else:
                true_coords_resolved_mask = true_coords_resolved_mask.squeeze(0)

            return_dict["true_coords"] = true_coords
            return_dict["true_coords_resolved_mask"] = true_coords_resolved_mask
            return_dict["rmsds"] = 0
            return_dict["best_rmsd_recall"] = 0
            return_dict["best_rmsd_precision"] = 0

        return return_dict

    def _compute_affinity_loss(self, out, batch):
        """Affinity loss from a forward `out` and `batch`. Returns (value, dict).
        Extracted so CL baselines (A-GEM reference grad) can reuse it."""
        if not self.affinity_prediction:
            zero = torch.tensor(0.0, device=batch["token_index"].device)
            return zero, {}
        has_affinity_labels = (
            "affinity_target_value" in batch
            and batch.get("affinity_target_mask", torch.tensor(0.0)).sum().item() > 0
        )
        if not has_affinity_labels:
            zero = torch.tensor(0.0, device=batch["token_index"].device)
            return zero, {}
        if self.affinity_ensemble:
            dict_out_affinity1 = {
                "affinity_pred_value": out["affinity_pred_value1"],
                "affinity_logits_binary": out["affinity_logits_binary1"],
            }
            dict_out_affinity2 = {
                "affinity_pred_value": out["affinity_pred_value2"],
                "affinity_logits_binary": out["affinity_logits_binary2"],
            }
            affinity_loss1, affinity_loss_dict1 = affinity_loss(
                output=dict_out_affinity1, feats=batch, focal_alpha=0.8,
                absolute_weight=self.training_args.get("affinity_absolute_weight", 1.0),
                pairwise_weight=self.training_args.get("affinity_pairwise_weight", 2.0),
                binary_weight=self.training_args.get("affinity_binary_weight", 1.0),
                huber_delta=self.training_args.get("affinity_huber_delta", 0.5),
                focal_gamma=self.training_args.get("affinity_focal_gamma", 2.0),
                max_pairs_per_assay=self.training_args.get("affinity_max_pairs", 50),
                apply_mw_correction=False,
            )
            affinity_loss2, affinity_loss_dict2 = affinity_loss(
                output=dict_out_affinity2, feats=batch, focal_alpha=0.6,
                absolute_weight=self.training_args.get("affinity_absolute_weight", 1.0),
                pairwise_weight=self.training_args.get("affinity_pairwise_weight", 2.0),
                binary_weight=self.training_args.get("affinity_binary_weight", 1.0),
                huber_delta=self.training_args.get("affinity_huber_delta", 0.5),
                focal_gamma=self.training_args.get("affinity_focal_gamma", 2.0),
                max_pairs_per_assay=self.training_args.get("affinity_max_pairs", 50),
                apply_mw_correction=False,
            )
            affinity_loss_value = affinity_loss1 + affinity_loss2
            affinity_loss_dict = {
                "affinity_loss_model1": affinity_loss1.detach(),
                "affinity_loss_model2": affinity_loss2.detach(),
                **{f"model1/{k}": v for k, v in affinity_loss_dict1.items()},
                **{f"model2/{k}": v for k, v in affinity_loss_dict2.items()},
            }
        else:
            affinity_loss_value, affinity_loss_dict = affinity_loss(
                output=out, feats=batch,
                absolute_weight=self.training_args.get("affinity_absolute_weight", 1.0),
                pairwise_weight=self.training_args.get("affinity_pairwise_weight", 2.0),
                binary_weight=self.training_args.get("affinity_binary_weight", 1.0),
                huber_delta=self.training_args.get("affinity_huber_delta", 1.0),
                focal_alpha=self.training_args.get("affinity_focal_alpha", 0.5),
                focal_gamma=self.training_args.get("affinity_focal_gamma", 2.0),
                max_pairs_per_assay=self.training_args.get("affinity_max_pairs", 50),
                apply_mw_correction=False,
            )
        return affinity_loss_value, affinity_loss_dict

    def _affinity_pointwise(self, out, batch):
        """Per-record absolute+binary affinity loss and its batch reduction, with the
        same component weights and ensemble handling as _compute_affinity_loss."""
        from boltz.model.loss.affinity import affinity_pointwise
        ta = self.training_args
        if self.affinity_ensemble:
            kw = dict(absolute_weight=ta.get("affinity_absolute_weight", 1.0),
                      binary_weight=ta.get("affinity_binary_weight", 1.0),
                      huber_delta=ta.get("affinity_huber_delta", 0.5),
                      focal_gamma=ta.get("affinity_focal_gamma", 2.0))
            p1, b1 = affinity_pointwise({"affinity_pred_value": out["affinity_pred_value1"],
                                         "affinity_logits_binary": out["affinity_logits_binary1"]},
                                        batch, focal_alpha=0.8, **kw)
            p2, b2 = affinity_pointwise({"affinity_pred_value": out["affinity_pred_value2"],
                                         "affinity_logits_binary": out["affinity_logits_binary2"]},
                                        batch, focal_alpha=0.6, **kw)
            if p1 is None or p2 is None:
                return None, None
            return p1 + p2, b1 + b2
        return affinity_pointwise(
            out, batch,
            absolute_weight=ta.get("affinity_absolute_weight", 1.0),
            binary_weight=ta.get("affinity_binary_weight", 1.0),
            huber_delta=ta.get("affinity_huber_delta", 1.0),
            focal_alpha=ta.get("affinity_focal_alpha", 0.5),
            focal_gamma=ta.get("affinity_focal_gamma", 2.0))

    def training_step(self, batch: dict[str, Tensor], batch_idx: int) -> Tensor:
        # A-GEM: stash a CLEAN copy of source batches BEFORE the forward mutates
        # them in place (coords gets reshaped, which breaks the replayed forward).
        if self.agem and self._agem_mem is not None and "group_id" in batch:
            _g = batch["group_id"]
            _g = _g[0] if (torch.is_tensor(_g) or isinstance(_g, (list, tuple))) else _g
            _gid = int(_g.item() if torch.is_tensor(_g) else _g)
            if _gid != 0:  # source (old-task) proxy sample
                if self.agem_group:
                    self._agem_mem.add(batch, _gid)   # per-proxy-group memory (ours)
                else:
                    self._agem_mem.add(batch)
        # Sample recycling steps
        if self.no_random_recycling_training:
            recycling_steps = self.training_args.recycling_steps
        else:
            rgn = np.random.default_rng(self.global_step)
            recycling_steps = rgn.integers(
                0, self.training_args.recycling_steps + 1
            ).item()

        if self.training_args.get("sampling_steps_random", None) is not None:
            rgn_samplng_steps = np.random.default_rng(self.global_step)
            sampling_steps = rgn_samplng_steps.choice(
                self.training_args.sampling_steps_random
            )
        else:
            sampling_steps = self.training_args.sampling_steps

        # Compute the forward pass
        out = self(
            feats=batch,
            recycling_steps=recycling_steps,
            num_sampling_steps=sampling_steps,
            multiplicity_diffusion_train=self.training_args.diffusion_multiplicity,
            diffusion_samples=self.training_args.diffusion_samples,
        )

        # Compute losses
        if self.structure_prediction_training:
            disto_loss, _ = distogram_loss(
                out,
                batch,
                aggregate_distogram=self.aggregate_distogram,
            )
            try:
                diffusion_loss_dict = self.structure_module.compute_loss(
                    batch,
                    out,
                    multiplicity=self.training_args.diffusion_multiplicity,
                    **self.diffusion_loss_args,
                )
            except Exception as e:
                print(f"Skipping batch {batch_idx} due to error: {e}")
                return None

            if self.predict_bfactor:
                bfactor_loss = bfactor_loss_fn(out, batch)
            else:
                bfactor_loss = 0.0

        else:
            disto_loss = 0.0
            bfactor_loss = 0.0
            diffusion_loss_dict = {"loss": 0.0, "loss_breakdown": {}}
        # Skip confidence loss computation if weight is 0 (affinity-only fine-tuning)
        if self.confidence_prediction and self.training_args.confidence_loss_weight > 0:
            try:
                # confidence model symmetry correction
                return_dict = self.get_true_coordinates(
                    batch,
                    out,
                    diffusion_samples=self.training_args.diffusion_samples,
                    symmetry_correction=self.training_args.symmetry_correction,
                )
            except Exception as e:
                # print(f"Skipping batch with id {batch['pdb_id']} due to error: {e}")
                batch_id = batch.get('pdb_id', batch.get('record_id', 'unknown'))
                print(f"Skipping batch with id {batch_id} due to error: {e}")
                return None

            true_coords = return_dict["true_coords"]
            true_coords_resolved_mask = return_dict["true_coords_resolved_mask"]

            # TODO remove once multiple conformers are supported
            K = true_coords.shape[1]
            assert K == 1, (
                f"Confidence_prediction is not supported for num_ensembles_val={K}."
            )

            # For now, just take the only conformer.
            true_coords = true_coords.squeeze(1)  # (S, L, 3)
            batch["frames_idx"] = batch["frames_idx"].squeeze(
                1
            )  # remove conformer dimension
            batch["frame_resolved_mask"] = batch["frame_resolved_mask"].squeeze(
                1
            )  # remove conformer dimension

            confidence_loss_dict = confidence_loss(
                out,
                batch,
                true_coords,
                true_coords_resolved_mask,
                token_level_confidence=self.token_level_confidence,
                alpha_pae=self.alpha_pae,
                multiplicity=self.training_args.diffusion_samples,
            )

        else:
            confidence_loss_dict = {
                "loss": torch.tensor(0.0, device=batch["token_index"].device),
                "loss_breakdown": {},
            }


        # MODIFICATION: Integrate affinity loss into training
        # Compute affinity loss if affinity prediction is enabled and labels present
        affinity_loss_value, affinity_loss_dict = self._compute_affinity_loss(out, batch)

        # Aggregate losses
        # NOTE: we already have an implicit weight in the losses induced by dataset sampling
        # NOTE: this logic works only for datasets with confidence labels
        # ours: group-DRO reweights the affinity term by source-proxy worst-group
        if self.group_dro is not None and ("group_id" in batch):
            # Per-record RPR.  Batches are single-stream (TrainingDataset fixes the
            # stream per batch), but one assay can span several families (134 of the
            # 1,020 source assays), so the family weight and the theta_0 baseline are
            # applied per record.  Delta uses only the per-record terms (absolute +
            # binary) -- exactly what the batch-1 theta_0 cache measured -- and the
            # batch-level pairwise term is added unweighted.
            gid = batch["group_id"]
            gid = (gid if torch.is_tensor(gid) else torch.as_tensor(gid))
            gid = gid.view(-1).long().to(affinity_loss_value.device)
            src = gid != 0
            # One line per rank on the first source batch, so a run's log shows that
            # family groups and the theta_0 baseline actually reached the loss.  Their
            # silent absence is how the first RPR launch trained a different objective.
            if bool(src.any()) and not getattr(self, "_rpr_announced", False):
                self._rpr_announced = True
                print(f"[rpr] first source batch: group_id={gid.tolist()} "
                      f"theta0_loss={'yes' if 'theta0_loss' in batch else 'NO'} "
                      f"n_groups={self.group_dro.n}", flush=True)
            if bool(src.any()) and not bool(src.all()):
                self._mixed_warn = getattr(self, "_mixed_warn", 0) + 1
                if self._mixed_warn <= 5:
                    print(f"[rpr] WARNING mixed-stream batch group_id={gid.tolist()}",
                          flush=True)
            per, point = self._affinity_pointwise(out, batch)
            if per is None:
                per = torch.zeros(gid.numel(), device=gid.device)
                point = affinity_loss_value.detach() * 0
            t0 = batch.get("theta0_loss", None)
            if t0 is None:
                base = torch.zeros_like(per)
            else:
                base = (t0 if torch.is_tensor(t0) else torch.as_tensor(t0))
                base = base.view(-1).to(device=per.device, dtype=per.dtype)
            # always called, also on target batches (k=0): it all-reduces group stats
            dro = self.group_dro.step_samples(gid[src] - 1, per[src], base[src])
            if not bool(src.any()):
                affinity_term = affinity_loss_value + 0.0 * dro
            else:
                rest = affinity_loss_value - point          # pairwise term
                # Ablation switch (default on): drop the unweighted source pairwise term.
                if not self.training_args.get("dro_source_pairwise", True):
                    rest = rest * 0.0
                affinity_term = rest + (per[~src].sum() + dro * src.sum()) / gid.numel()
                if not (self.global_step % self.log_loss_every_steps):
                    self.log("train/rpr_term", dro.detach())
        else:
            affinity_term = self.training_args.get("affinity_loss_weight", 1.0) * affinity_loss_value
        loss = (
            self.training_args.confidence_loss_weight * confidence_loss_dict["loss"]
            + self.training_args.diffusion_loss_weight * diffusion_loss_dict["loss"]
            + self.training_args.distogram_loss_weight * disto_loss
            + self.training_args.get("bfactor_loss_weight", 0.0) * bfactor_loss
            + affinity_term  # Affinity loss (group-DRO weighted when ours is enabled)
        )
        # CL baseline: parameter-anchoring penalty (L2-SP / EWC)
        if self.anchor_reg:
            if self._anchor is None:
                from boltz.model.loss.param_anchor import ParamAnchor
                # EWC differs from L2-SP only by the Fisher diagonal; loading it is
                # what makes anchor_reg="ewc" a different algorithm rather than the
                # same penalty under another name.
                fisher = None
                if str(self.anchor_reg).lower() == "ewc":
                    fpath = self.training_args.get("fisher_path", None)
                    if not fpath:
                        raise ValueError(
                            "anchor_reg='ewc' needs training_args.fisher_path; "
                            "without a Fisher this is L2-SP under a different name")
                    fisher = torch.load(fpath, map_location="cpu")
                    print(f"[EWC] loaded Fisher diagonal from {fpath} "
                          f"({len(fisher)} tensors)", flush=True)
                self._anchor = ParamAnchor(self, lam=self.anchor_lambda, fisher=fisher)
            loss = loss + self._anchor.penalty(self)

        # helper: is this a source (old-task) sample? group_id 0 = target peptides.
        def _is_source(b):
            if "group_id" not in b:
                return False
            g = b["group_id"]
            g = g[0] if (torch.is_tensor(g) or isinstance(g, (list, tuple))) else g
            return int(g.item() if torch.is_tensor(g) else g) != 0

        # CL baseline: LwF output distillation on source samples only.
        if self.distill and self._distiller is not None and _is_source(batch):
            kd = self._distiller.kd_loss(out, self.affinity_ensemble)
            if kd is not None:
                loss = loss + kd
                if not (self.global_step % self.log_loss_every_steps):
                    self.log("train/distill_kd", kd.detach())

        # (A-GEM memory is filled at the top of training_step, before the forward
        # mutates the batch, so the replayed reference forward gets valid coords.)

        if not (self.global_step % self.log_loss_every_steps):
            # Log losses
            if self.validate_structure:
                self.log("train/distogram_loss", disto_loss)
                self.log("train/diffusion_loss", diffusion_loss_dict["loss"])
                for k, v in diffusion_loss_dict["loss_breakdown"].items():
                    self.log(f"train/{k}", v)

            if self.confidence_prediction and self.training_args.confidence_loss_weight > 0:
                self.train_confidence_loss_logger.update(
                    confidence_loss_dict["loss"].detach()
                )
                for k in self.train_confidence_loss_dict_logger:
                    self.train_confidence_loss_dict_logger[k].update(
                        (
                            confidence_loss_dict["loss_breakdown"][k].detach()
                            if torch.is_tensor(
                                confidence_loss_dict["loss_breakdown"][k]
                            )
                            else confidence_loss_dict["loss_breakdown"][k]
                        )
                    )
            # NEW: Log affinity loss components
            if self.affinity_prediction and affinity_loss_dict:
                for k, v in affinity_loss_dict.items():
                    self.log(f"train/{k}", v)
                # Gate: the pairwise difference loss is exactly 0 unless a batch holds
                # two records from one assay, and that chain was silently broken in
                # v1-v4 (no assay_id reached the sampler).  CSVLogger only flushes
                # every 100 steps, so a short smoke test proves nothing; print it.
                self._pw_seen = getattr(self, "_pw_seen", 0.0)
                step = int(self.global_step)
                if step <= 200:
                    # the ensemble prefixes component keys with model1/ model2/; the bare
                    # key only exists without the ensemble, so the gate never printed
                    pw = affinity_loss_dict.get("affinity_pairwise_loss",
                                                affinity_loss_dict.get("model1/affinity_pairwise_loss", None))
                    if pw is not None:
                        pwv = float(pw.detach()) if hasattr(pw, "detach") else float(pw)
                        self._pw_seen = max(self._pw_seen, pwv)
                        if step % 20 == 0 or step == 200:
                            print(f"[pairwise-gate] step={step} "
                                  f"affinity_pairwise_loss={pwv:.6f} "
                                  f"max_so_far={self._pw_seen:.6f}", flush=True)
                        if step == 200:
                            verdict = "PASS" if self._pw_seen > 0 else "FAIL"
                            print(f"[pairwise-gate] {verdict}: max over first 200 steps "
                                  f"= {self._pw_seen:.6f}", flush=True)
            self.log("train/loss", loss)
            self.training_log()
        if os.environ.get("BOLTZ_MEMPRINT"):
            L = int(batch["token_pad_mask"].shape[1]) if "token_pad_mask" in batch else -1
            print(f"[mem] step={int(self.global_step)} B={int(batch['token_pad_mask'].shape[0]) if L > 0 else -1} "
                  f"L={L} peak_gb={torch.cuda.max_memory_allocated() / 2**30:.1f}", flush=True)
            torch.cuda.reset_peak_memory_stats()
        return loss

    def on_before_optimizer_step(self, optimizer):
        """A-GEM: project the current gradient so it does not increase the loss on
        a random source memory batch. Runs after Lightning's backward, before step.

        DDP-safe (multi-GPU): the main gradient g is already all-reduced by
        Lightning's backward, so it is identical across ranks. The reference
        gradient g_ref is computed under ``no_sync()`` (so the second backward does
        NOT re-fire the DDP reducer -> avoids 'marked ready twice'), then manually
        all-reduced (AVG) so every rank projects with the SAME g_ref and parameters
        stay in sync. On a single GPU both steps are no-ops -> original behaviour.
        """
        if not self.agem or self._agem_mem is None:
            return
        import contextlib
        import torch.distributed as dist
        from boltz.model.loss.agem import project

        world_size = int(getattr(self.trainer, "world_size", 1) or 1)
        distributed = world_size > 1 and dist.is_available() and dist.is_initialized()

        # Whether the memory is non-empty is a PER-RANK fact: it is filled from source
        # batches only and is not restored from the checkpoint, so right after a resume
        # some ranks have it and some do not.  Returning early on only those ranks skips
        # the all-reduces that _sync_ref_grad issues below on the others -> collective
        # mismatch -> deadlock (this hung the agem/gagem resumes at SeqNum=32, with two
        # ranks stuck on an 8192-element ALLREDUCE and two on Lightning's scalar one).
        # Agree on readiness first; MIN means we simply skip projection for the handful
        # of warm-up steps until every rank has memory, which is the from-scratch
        # behaviour and keeps g_ref unbiased by zero-contributing ranks.
        ready = torch.tensor([1 if len(self._agem_mem) > 0 else 0],
                             device=self.device, dtype=torch.int32)
        if distributed:
            dist.all_reduce(ready, op=dist.ReduceOp.MIN)
        if int(ready.item()) == 0:
            return
        ddp_module = getattr(self.trainer, "model", None)
        no_sync = (lambda: ddp_module.no_sync()) if (distributed and hasattr(ddp_module, "no_sync")) \
            else (lambda: contextlib.nullcontext())

        # 1. snapshot the current (target) gradient g (already DDP-synced)
        g = {n: p.grad.detach().clone()
             for n, p in self.named_parameters()
             if p.requires_grad and p.grad is not None}
        if not g:
            return

        def _local_ref_grad(mem_batch):
            """LOCAL reference gradient (no_sync 2nd backward, NO all-reduce).
            Returns per-rank g_ref dict, or None if unavailable/failed."""
            if mem_batch is None:
                return None
            mb = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in mem_batch.items()}
            self.zero_grad(set_to_none=True)
            try:
                with no_sync():
                    out = self(
                        feats=mb,
                        recycling_steps=self.training_args.recycling_steps,
                        num_sampling_steps=self.training_args.sampling_steps,
                        multiplicity_diffusion_train=self.training_args.diffusion_multiplicity,
                        diffusion_samples=self.training_args.diffusion_samples,
                    )
                    ref_loss, _ = self._compute_affinity_loss(out, mb)
                    if not (torch.is_tensor(ref_loss) and ref_loss.requires_grad):
                        return None
                    ref_loss.backward()
            except Exception as e:
                import traceback
                print(f"[A-GEM] skip ref-grad: {type(e).__name__}: {e!r}", flush=True)
                if not getattr(self, "_agem_traced", False):
                    traceback.print_exc(); self._agem_traced = True
                return None
            return {n: p.grad.detach().clone()
                    for n, p in self.named_parameters()
                    if p.requires_grad and p.grad is not None}

        def _sync_ref_grad(local):
            """Average a (possibly None) LOCAL g_ref across ranks over a FIXED param
            order -> every rank issues identical collectives (DDP-safe even when
            some ranks lack this group's memory). Returns synced g_ref dict."""
            gr = {}
            for n, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                t = None if local is None else local.get(n)
                t = torch.zeros_like(p) if t is None else t.clone()
                if distributed:
                    dist.all_reduce(t, op=dist.ReduceOp.SUM)
                    t /= world_size
                gr[n] = t
            return gr

        def _dot(a, b):
            s = 0.0
            for n, v in b.items():
                if n in a:
                    s += (a[n] * v).sum().item()
            return s

        # 2-3. compute reference gradient(s) and project
        dot = 0.0
        if self.agem_group:
            # ours: iterate a FIXED group set (same on every rank) and project
            # against the WORST-conflicting proxy group. Ranks that lack a group's
            # memory contribute zeros to that group's all-reduce -> no deadlock.
            n_src = int(self.training_args.get("dro_n_source_groups", 2))
            worst_dot, worst_gref = 0.0, None
            for gid in range(1, n_src + 1):
                gref = _sync_ref_grad(_local_ref_grad(self._agem_mem.sample(gid)))
                d = _dot(g, gref)
                if d < worst_dot:      # most negative = most violated group
                    worst_dot, worst_gref = d, gref
            if worst_gref is not None:
                g_proj, dot = project(g, worst_gref)
            else:
                g_proj = g            # no group violated -> keep target gradient
        else:
            gref = _sync_ref_grad(_local_ref_grad(self._agem_mem.sample()))
            dot = _dot(g, gref)
            g_proj = project(g, gref)[0]

        # 4. write projected gradient back
        self.zero_grad(set_to_none=True)
        for n, p in self.named_parameters():
            if n in g_proj:
                p.grad = g_proj[n]
        if not (self.global_step % self.log_loss_every_steps):
            self.log("train/agem_dot", float(dot))

    def training_log(self):
        # The reference passes (EWC Fisher, theta_0 loss cache) call training_step
        # directly, with no Trainer attached.  self.log() only warns in that state,
        # but self.trainer raises, so logging would abort a pass that is otherwise
        # perfectly well defined.  Skip the logging rather than the computation.
        if getattr(self, "_trainer", None) is None:
            return
        self.log("train/grad_norm", self.gradient_norm(self), prog_bar=False)
        self.log("train/param_norm", self.parameter_norm(self), prog_bar=False)

        lr = self.trainer.optimizers[0].param_groups[0]["lr"]
        self.log("lr", lr, prog_bar=False)

        self.log(
            "train/param_norm_msa_module",
            self.parameter_norm(self.msa_module),
            prog_bar=False,
        )

        self.log(
            "train/param_norm_pairformer_module",
            self.parameter_norm(self.pairformer_module),
            prog_bar=False,
        )

        self.log(
            "train/param_norm_structure_module",
            self.parameter_norm(self.structure_module),
            prog_bar=False,
        )

        if self.confidence_prediction:
            self.log(
                "train/grad_norm_confidence_module",
                self.gradient_norm(self.confidence_module),
                prog_bar=False,
            )
            self.log(
                "train/param_norm_confidence_module",
                self.parameter_norm(self.confidence_module),
                prog_bar=False,
            )
        if self.affinity_prediction:
            if self.affinity_ensemble:
                self.log(
                    "train/param_norm_affinity_prediction_module1",
                    self.parameter_norm(self.affinity_module1),
                    prog_bar=False,
                    on_step=True,
                )
                self.log(
                    "train/param_norm_affinity_prediction_module2",
                    self.parameter_norm(self.affinity_module2),
                    prog_bar=False,
                    on_step=True,
                )
            else:
                self.log(
                    "train/param_norm_affinity_prediction_module",
                    self.parameter_norm(self.affinity_module),
                    prog_bar=False,
                    on_step=True,
                )

    def on_train_epoch_end(self):
        if self.confidence_prediction and self.training_args.confidence_loss_weight > 0:
            self.log(
                "train/confidence_loss",
                self.train_confidence_loss_logger,
                prog_bar=False,
                on_step=False,
                on_epoch=True,
            )
            for k, v in self.train_confidence_loss_dict_logger.items():
                self.log(f"train/{k}", v, prog_bar=False, on_step=False, on_epoch=True)

    def gradient_norm(self, module):
        parameters = [
            p.grad.norm(p=2) ** 2
            for p in module.parameters()
            if p.requires_grad and p.grad is not None
        ]
        if len(parameters) == 0:
            return torch.tensor(
                0.0, device="cuda" if torch.cuda.is_available() else "cpu"
            )
        norm = torch.stack(parameters).sum().sqrt()
        return norm

    def parameter_norm(self, module):
        parameters = [p.norm(p=2) ** 2 for p in module.parameters() if p.requires_grad]
        if len(parameters) == 0:
            return torch.tensor(
                0.0, device="cuda" if torch.cuda.is_available() else "cpu"
            )
        norm = torch.stack(parameters).sum().sqrt()
        return norm

    def validation_step(self, batch: dict[str, Tensor], batch_idx: int):
        if self.validate_structure:
            try:
                msg = "Only batch=1 is supported for validation"
                assert batch["idx_dataset"].shape[0] == 1, msg

                # Select validator based on dataset
                idx_dataset = batch["idx_dataset"][0].item()
                validator = self.validator_mapper[idx_dataset]

                # Run forward pass
                out = validator.run_model(
                    model=self, batch=batch, idx_dataset=idx_dataset
                )
                # Compute validation step
                validator.process(
                    model=self, batch=batch, out=out, idx_dataset=idx_dataset
                )
            except RuntimeError as e:  # catch out of memory exceptions
                idx_dataset = batch["idx_dataset"][0].item()
                if "out of memory" in str(e):
                    msg = f"| WARNING: ran out of memory, skipping batch, {idx_dataset}"
                    print(msg)
                    torch.cuda.empty_cache()
                    gc.collect()
                    return
                raise e
        else:
            try:
                out = self(
                    batch,
                    recycling_steps=self.validation_args.recycling_steps,
                    num_sampling_steps=self.validation_args.sampling_steps,
                    diffusion_samples=self.validation_args.diffusion_samples,
                    run_confidence_sequentially=self.validation_args.get(
                        "run_confidence_sequentially", False
                    ),
                )
                # NEW: Add affinity validation metrics
                if self.affinity_prediction:
                    has_affinity_labels = (
                            "affinity_target_value" in batch and
                            batch.get("affinity_target_mask",
                                      torch.tensor(0.0)).sum().item() > 0
                    )

                    if has_affinity_labels:
                        affinity_pred = out.get("affinity_pred_value")
                        affinity_target = batch["affinity_target_value"]
                        affinity_mask = batch["affinity_target_mask"].bool()

                        if affinity_mask.any():
                            mae = torch.abs(affinity_pred[affinity_mask] - affinity_target[affinity_mask]).mean()
                            rmse = torch.sqrt(((affinity_pred[affinity_mask] - affinity_target[affinity_mask]) ** 2).mean())
                            self.log("val/affinity_mae", mae, sync_dist=True)
                            self.log("val/affinity_rmse", rmse, sync_dist=True)

                            # NOTE: Pearson correlation CANNOT be computed per-batch with batch_size=1
                            # We accumulate all predictions and compute at epoch end

                            # Save predictions for later export
                            record_id = batch.get("record_id", batch.get("id", f"sample_{batch_idx}"))
                            if isinstance(record_id, (list, tuple)):
                                record_id = record_id[0]
                            if isinstance(record_id, torch.Tensor):
                                record_id = record_id.item() if record_id.numel() == 1 else record_id[0].item()

                            # Store predictions for this batch
                            for i, (pred, target, mask) in enumerate(zip(
                                    affinity_pred.cpu().numpy(),
                                    affinity_target.cpu().numpy(),
                                    affinity_mask.cpu().numpy()
                            )):
                                if mask:
                                    pred1 = out.get("affinity_pred_value1")
                                    pred2 = out.get("affinity_pred_value2")
                                    prob_binary = out.get("affinity_probability_binary")

                                    pred_dict = {
                                        "sample_id": str(record_id),
                                        "affinity_pred": float(pred),
                                        "affinity_target": float(target),
                                        "affinity_error": float(pred - target),
                                        "affinity_abs_error": float(abs(pred - target)),
                                    }

                                    # Add ensemble predictions if available
                                    if pred1 is not None and self.affinity_ensemble:
                                        pred_dict["affinity_pred_model1"] = float(pred1[i].cpu().numpy())
                                    if pred2 is not None and self.affinity_ensemble:
                                        pred_dict["affinity_pred_model2"] = float(pred2[i].cpu().numpy())
                                    if prob_binary is not None:
                                        pred_dict["affinity_probability_binary"] = float(prob_binary[i].cpu().numpy())

                                    self.validation_predictions.append(pred_dict)
            except RuntimeError as e:  # catch out of memory exceptions
                idx_dataset = batch["idx_dataset"][0].item()
                if "out of memory" in str(e):
                    msg = f"| WARNING: ran out of memory, skipping batch, {idx_dataset}"
                    print(msg)
                    torch.cuda.empty_cache()
                    gc.collect()
                    return
                raise e
    def _compute_affinity_metrics(self, predictions_list):
        """Compute affinity metrics.
        predictions_list : List of prediction dictionaries with 'affinity_pred' and 'affinity_target'
        Returns: Dictionary with computed metrics (pearson, r2, mae, rmse)
        """
        if len(predictions_list) == 0:
            return None

        # Extract predictions from this GPU
        preds = torch.tensor([p['affinity_pred'] for p in predictions_list]).to(self.device)
        targets = torch.tensor([p['affinity_target'] for p in predictions_list]).to(self.device)

        # Gather from all GPUs if using DDP
        if self.trainer.world_size > 1:
            preds = self.all_gather(preds).flatten()
            targets = self.all_gather(targets).flatten()

        if len(preds) < 2:
            return None

        pred_mean = preds.mean()
        target_mean = targets.mean()
        pred_centered = preds - pred_mean
        target_centered = targets - target_mean

        pearson = (pred_centered * target_centered).sum() / (
            torch.sqrt((pred_centered ** 2).sum() * (target_centered ** 2).sum()) + 1e-8
        )

        ss_res = ((targets - preds) ** 2).sum()
        ss_tot = ((targets - target_mean) ** 2).sum()
        r2 = 1 - (ss_res / (ss_tot + 1e-8))

        mae = torch.abs(preds - targets).mean()
        rmse = torch.sqrt(((preds - targets) ** 2).mean())

        return {
            'pearson': pearson,
            'r2': r2,
            'mae': mae,
            'rmse': rmse,
            'num_samples': len(preds),
        }

    def on_validation_epoch_end(self):
        """Aggregate all metrics for each validator."""
        if self.validate_structure:
            for validator in self.validator_mapper.values():
                # This will aggregate, compute and log all metrics
                validator.on_epoch_end(model=self)

        # Compute and save affinity metrics across entire validation set
        if self.affinity_prediction and len(self.validation_predictions) > 0:

            metrics = self._compute_affinity_metrics(self.validation_predictions)
            if metrics is not None:
                self.log("val/affinity_pearson", metrics['pearson'], rank_zero_only=True)
                self.log("val/affinity_r2", metrics['r2'], rank_zero_only=True)
                self.log("val/affinity_epoch_mae", metrics['mae'], rank_zero_only=True)
                self.log("val/affinity_epoch_rmse", metrics['rmse'], rank_zero_only=True)

                # Save predictions to CSV
                if self.trainer.is_global_zero:
                    output_dir = Path(self.trainer.default_root_dir) / "validation_predictions"
                    output_dir.mkdir(exist_ok=True, parents=True)
                    csv_path = output_dir / f"val_predictions_epoch_{self.current_epoch}.csv"

                    fieldnames = list(self.validation_predictions[0].keys())
                    with open(csv_path, 'w', newline='') as csvfile:
                        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(self.validation_predictions)

            # Clear predictions for next epoch
            self.validation_predictions = []

    def predict_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> dict:
        try:
            out = self(
                batch,
                recycling_steps=self.predict_args["recycling_steps"],
                num_sampling_steps=self.predict_args["sampling_steps"],
                diffusion_samples=self.predict_args["diffusion_samples"],
                max_parallel_samples=self.predict_args["max_parallel_samples"],
                run_confidence_sequentially=True,
            )
            pred_dict = {"exception": False}
            if "keys_dict_batch" in self.predict_args:
                for key in self.predict_args["keys_dict_batch"]:
                    pred_dict[key] = batch[key]

            pred_dict["masks"] = batch["atom_pad_mask"]
            pred_dict["token_masks"] = batch["token_pad_mask"]
            pred_dict["s"] = out["s"]
            pred_dict["z"] = out["z"]

            if "keys_dict_out" in self.predict_args:
                for key in self.predict_args["keys_dict_out"]:
                    pred_dict[key] = out[key]
            pred_dict["coords"] = out["sample_atom_coords"]
            if self.confidence_prediction:
                # pred_dict["confidence"] = out.get("ablation_confidence", None)
                pred_dict["pde"] = out["pde"]
                pred_dict["plddt"] = out["plddt"]
                pred_dict["confidence_score"] = (
                    4 * out["complex_plddt"]
                    + (
                        out["iptm"]
                        if not torch.allclose(
                            out["iptm"], torch.zeros_like(out["iptm"])
                        )
                        else out["ptm"]
                    )
                ) / 5

                pred_dict["complex_plddt"] = out["complex_plddt"]
                pred_dict["complex_iplddt"] = out["complex_iplddt"]
                pred_dict["complex_pde"] = out["complex_pde"]
                pred_dict["complex_ipde"] = out["complex_ipde"]
                if self.alpha_pae > 0:
                    pred_dict["pae"] = out["pae"]
                    pred_dict["ptm"] = out["ptm"]
                    pred_dict["iptm"] = out["iptm"]
                    pred_dict["ligand_iptm"] = out["ligand_iptm"]
                    pred_dict["protein_iptm"] = out["protein_iptm"]
                    pred_dict["pair_chains_iptm"] = out["pair_chains_iptm"]
            if self.affinity_prediction:
                pred_dict["affinity_pred_value"] = out["affinity_pred_value"]
                pred_dict["affinity_probability_binary"] = out[
                    "affinity_probability_binary"
                ]
                if self.affinity_ensemble:
                    pred_dict["affinity_pred_value1"] = out["affinity_pred_value1"]
                    pred_dict["affinity_probability_binary1"] = out[
                        "affinity_probability_binary1"
                    ]
                    pred_dict["affinity_pred_value2"] = out["affinity_pred_value2"]
                    pred_dict["affinity_probability_binary2"] = out[
                        "affinity_probability_binary2"
                    ]
            return pred_dict

        except RuntimeError as e:  # catch out of memory exceptions
            if "out of memory" in str(e):
                print("| WARNING: ran out of memory, skipping batch")
                torch.cuda.empty_cache()
                gc.collect()
                return {"exception": True}
            else:
                raise e

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Configure the optimizer."""
        param_dict = dict(self.named_parameters())

        if self.structure_prediction_training:
            all_parameter_names = [
                pn for pn, p in self.named_parameters() if p.requires_grad
            ]
        else:
            all_parameter_names = [
                pn
                for pn, p in self.named_parameters()
                if p.requires_grad
                and ("out_token_feat_update" in pn or "confidence_module" in pn or "affinity_module" in pn)
            ]

        if self.training_args.get("weight_decay", 0.0) > 0:
            w_decay = self.training_args.get("weight_decay", 0.0)
            if self.training_args.get("weight_decay_exclude", False):
                nodecay_params_names = [
                    pn
                    for pn in all_parameter_names
                    if (
                        "norm" in pn
                        or "rel_pos" in pn
                        or ".s_init" in pn
                        or ".z_init_" in pn
                        or "token_bonds" in pn
                        or "embed_atom_features" in pn
                        or "dist_bin_pairwise_embed" in pn
                    )
                ]
                nodecay_params = [param_dict[pn] for pn in nodecay_params_names]
                decay_params = [
                    param_dict[pn]
                    for pn in all_parameter_names
                    if pn not in nodecay_params_names
                ]
                optim_groups = [
                    {"params": decay_params, "weight_decay": w_decay},
                    {"params": nodecay_params, "weight_decay": 0.0},
                ]
                optimizer = torch.optim.AdamW(
                    optim_groups,
                    betas=(
                        self.training_args.adam_beta_1,
                        self.training_args.adam_beta_2,
                    ),
                    eps=self.training_args.adam_eps,
                    lr=self.training_args.base_lr,
                )

            else:
                optimizer = torch.optim.AdamW(
                    [param_dict[pn] for pn in all_parameter_names],
                    betas=(
                        self.training_args.adam_beta_1,
                        self.training_args.adam_beta_2,
                    ),
                    eps=self.training_args.adam_eps,
                    lr=self.training_args.base_lr,
                    weight_decay=self.training_args.get("weight_decay", 0.0),
                )
        else:
            optimizer = torch.optim.AdamW(
                [param_dict[pn] for pn in all_parameter_names],
                betas=(self.training_args.adam_beta_1, self.training_args.adam_beta_2),
                eps=self.training_args.adam_eps,
                lr=self.training_args.base_lr,
                weight_decay=self.training_args.get("weight_decay", 0.0),
            )

        if self.training_args.lr_scheduler == "af3":
            scheduler = AlphaFoldLRScheduler(
                optimizer,
                base_lr=self.training_args.base_lr,
                max_lr=self.training_args.max_lr,
                warmup_no_steps=self.training_args.lr_warmup_no_steps,
                start_decay_after_n_steps=self.training_args.lr_start_decay_after_n_steps,
                decay_every_n_steps=self.training_args.lr_decay_every_n_steps,
                decay_factor=self.training_args.lr_decay_factor,
            )
            return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

        return optimizer

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        # Ignore the lr from the checkpoint
        lr = self.training_args.max_lr
        weight_decay = self.training_args.weight_decay
        if "optimizer_states" in checkpoint:
            for state in checkpoint["optimizer_states"]:
                for group in state["param_groups"]:
                    group["lr"] = lr
                    group["weight_decay"] = weight_decay
        if "lr_schedulers" in checkpoint:
            for scheduler in checkpoint["lr_schedulers"]:
                scheduler["max_lr"] = lr
                scheduler["base_lrs"] = [lr] * len(scheduler["base_lrs"])
                scheduler["_last_lr"] = [lr] * len(scheduler["_last_lr"])

        # Ignore the training diffusion_multiplicity and recycling steps from the checkpoint
        if "hyper_parameters" in checkpoint:
            checkpoint["hyper_parameters"]["training_args"]["max_lr"] = lr
            checkpoint["hyper_parameters"]["training_args"][
                "diffusion_multiplicity"
            ] = self.training_args.diffusion_multiplicity
            checkpoint["hyper_parameters"]["training_args"]["recycling_steps"] = (
                self.training_args.recycling_steps
            )
            checkpoint["hyper_parameters"]["training_args"]["weight_decay"] = (
                self.training_args.weight_decay
            )

    def configure_callbacks(self) -> list[Callback]:
        """Configure model callbacks.

        Returns
        -------
        List[Callback]
            List of callbacks to be used in the model.

        """
        return [EMA(self.ema_decay)] if self.use_ema else []
