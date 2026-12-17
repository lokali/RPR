import dataclasses
import hashlib
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import json
import numpy as np
import pytorch_lightning as pl
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from boltz.data import const
from boltz.data.crop.affinity import AffinityCropper
from boltz.data.crop.cropper import Cropper
from boltz.data.feature.featurizerv2 import Boltz2Featurizer
from boltz.data.feature.symmetry import get_symmetries
from boltz.data.filter.dynamic.filter import DynamicFilter
from boltz.data.mol import load_canonicals, load_molecules
from boltz.data.pad import pad_to_max
from boltz.data.sample.sampler import Sample, Sampler
from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
from boltz.data.types import MSA, Input, Manifest, Record, StructureV2
from boltz.data.parse.yaml import parse_yaml

@dataclass
class DatasetConfig:
    """Dataset configuration."""

    target_dir: str
    msa_dir: str
    mol_dir: str
    extra_mols_dir: str
    prob: float
    sampler: Sampler
    cropper: Cropper
    filters: Optional[list] = None
    split: Optional[str] = None
    manifest_path: Optional[str] = None
    # Optional per-dataset directory. This is required when replay datasets use
    # overlapping record IDs (for example, both contain ``train_00000``).
    # If omitted, DataConfig.embeddings_dir is used for backwards compatibility.
    embeddings_dir: Optional[str] = None
    # JSON mapping record id -> that sample's affinity loss under the pretrained
    # theta_0.  Turns the source-side objective from max_g R_g into max_g Delta_g,
    # where Delta_g = R_g(theta) - R_g(theta_0).  The two are not interchangeable:
    # a family can carry the highest absolute risk while having lost nothing, and
    # lowering the absolute maximum can still raise total source risk (see the
    # analysis in the paper).  Absent this file the group-DRO term falls back to
    # absolute losses, which is what every run before v7 actually optimised.
    theta0_loss_path: Optional[str] = None
    # Group the source side by protein family rather than by data-stream index.
    # JSON mapping record id -> family index (0-based).  Without it group_id is the
    # stream index, so worst-group optimisation ranges over a handful of streams
    # instead of the hundreds of families the objective is stated over.
    family_map_path: Optional[str] = None


@dataclass
class DataConfig:
    """Data configuration."""

    datasets: list[DatasetConfig]
    filters: list[DynamicFilter]
    featurizer: Boltz2Featurizer
    tokenizer: Boltz2Tokenizer
    mol_dir: str
    max_atoms: int
    max_tokens: int
    max_seqs: int
    samples_per_epoch: int
    batch_size: int
    num_workers: int
    random_seed: int
    pin_memory: bool
    symmetries: str
    atoms_per_window_queries: int
    min_dist: float
    max_dist: float
    num_bins: int
    overfit: Optional[int] = None
    pad_to_max_tokens: bool = False
    pad_to_max_atoms: bool = False
    pad_to_max_seqs: bool = False
    crop_validation: bool = False
    return_train_symmetries: bool = False
    return_val_symmetries: bool = True
    train_binder_pocket_conditioned_prop: float = 0.0
    val_binder_pocket_conditioned_prop: float = 0.0
    binder_pocket_cutoff_min: float = 4.0
    binder_pocket_cutoff_max: float = 20.0
    binder_pocket_sampling_geometric_p: float = 0.0
    contact_conditioned_prop: float = 0.0
    val_batch_size: int = 1
    compute_affinity: bool = False
    embeddings_dir: Optional[str] = None


@dataclass
class Dataset:
    """Data holder."""

    target_dir: Path
    msa_dir: Path
    mol_dir: Path
    extra_mols_dir: Path
    manifest: Manifest
    prob: float
    sampler: Sampler
    cropper: Cropper
    tokenizer: Boltz2Tokenizer
    featurizer: Boltz2Featurizer
    embeddings_dir: Optional[Path] = None
    # Carried from DatasetConfig.  TrainingDataset reads both with getattr on these
    # Dataset objects, and without the fields every lookup returned None: RPR ran on
    # stream-level groups with a zero theta_0 baseline, and A2's target family map
    # was ignored, while the config files looked correct.
    theta0_loss_path: Optional[str] = None
    family_map_path: Optional[str] = None


def load_input(
    record: Record,
    target_dir: Path,
    msa_dir: Path,
    mol_dir: Path,
    extra_mols_dir: Optional[Path] = None,
) -> Input:
    """Load the given input data.

    Parameters
    ----------
    record : Record
        The record to load.
    target_dir : Path
        The path to the data directory.
    msa_dir : Path
        The path to msa directory.
        mol_dir : Path
        The path to canonical molecules directory.
    extra_mols_dir : Optional[Path]
        The path to the extra molecules directory.

    Returns
    -------
    Input
        The loaded input.

    """
    # Reload YAML to get affinity information and SMILES-derived ligand mols
    yaml_path = target_dir / "yamls" / f"{record.id}.yaml"
    yaml_mols = {}

    if yaml_path.exists():

        ccd = load_canonicals(mol_dir)
        yaml_target = parse_yaml(yaml_path, ccd=ccd, mol_dir=mol_dir, boltz2=True)

        if yaml_target.record.affinity is not None:
            record = dataclasses.replace(record, affinity=yaml_target.record.affinity)

        # extra_mols from parse_yaml already has conformers
        if yaml_target.extra_mols:
            yaml_mols = yaml_target.extra_mols

    # Load the structure using StructureV2
    structure = StructureV2.load(target_dir / "structures" / f"pre_affinity_{record.id}.npz")

    msas = {}
    for chain in record.chains:
        msa_id = chain.msa_id
        if msa_id != -1 and msa_id != "":
            msa = MSA.load(msa_dir / f"{msa_id}.npz")
            msas[chain.chain_id] = msa

    # Load pickled molecules saved during prediction
    pickle_mols = {}
    if extra_mols_dir is not None:
        extra_mol_path = extra_mols_dir / f"{record.id}.pkl"
        if extra_mol_path.exists():
            with extra_mol_path.open("rb") as f:
                pickle_mols = pickle.load(f)  # noqa: S301

    all_extra_mols = {**yaml_mols, **pickle_mols}
    return Input(structure, msas, record=record, extra_mols=all_extra_mols)


def collate(data: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Collate the data.

    Parameters
    ----------
    data : list[dict[str, Tensor]]
        The data to collate.

    Returns
    -------
    dict[str, Tensor]
        The collated data.

    """
    # Get the keys
    keys = data[0].keys()

    # Collate the data
    collated = {}
    for key in keys:
        values = [d[key] for d in data]

        if key not in [
            "all_coords",
            "all_resolved_mask",
            "crop_to_all_atom_map",
            "chain_symmetries",
            "amino_acids_symmetries",
            "ligand_symmetries",
            "affinity_mw",
            "assay_id",
            "record_id",
        ]:
            # Check if values are tensors or scalars
            if isinstance(values[0], torch.Tensor):
                # Check if all have the same shape
                shape = values[0].shape
                if not all(v.shape == shape for v in values):
                    values, _ = pad_to_max(values, 0)
                else:
                    values = torch.stack(values, dim=0)
            elif values[0] is None or isinstance(values[0], str):
                pass
            else:
                # Handle scalar values (e.g., affinity values)
                values = torch.tensor(values)

        # Stack the values
        collated[key] = values

    return collated


class TrainingDataset(torch.utils.data.Dataset):
    """Base iterable dataset."""

    def __init__(
        self,
        datasets: list[Dataset],
        samples_per_epoch: int,
        symmetries: dict,
        canonicals: dict,
        max_atoms: int,
        max_tokens: int,
        max_seqs: int,
        pad_to_max_atoms: bool = False,
        pad_to_max_tokens: bool = False,
        pad_to_max_seqs: bool = False,
        atoms_per_window_queries: int = 32,
        min_dist: float = 2.0,
        max_dist: float = 22.0,
        num_bins: int = 64,
        overfit: Optional[int] = None,
        binder_pocket_conditioned_prop: Optional[float] = 0.0,
        contact_conditioned_prop: Optional[float] = 0.0,
        binder_pocket_cutoff_min: Optional[float] = 4.0,
        binder_pocket_cutoff_max: Optional[float] = 20.0,
        binder_pocket_sampling_geometric_p: Optional[float] = 0.0,
        return_symmetries: Optional[bool] = False,
        compute_affinity: bool = False,
        embeddings_dir: Optional[Path] = None,
    ) -> None:
        """Initialize the training dataset."""
        super().__init__()
        self.datasets = datasets
        self.probs = [d.prob for d in datasets]
        self.samples_per_epoch = samples_per_epoch
        self.symmetries = symmetries
        self.canonicals = canonicals
        self.max_tokens = max_tokens
        self.max_seqs = max_seqs
        self.max_atoms = max_atoms
        self.pad_to_max_tokens = pad_to_max_tokens
        self.pad_to_max_atoms = pad_to_max_atoms
        self.pad_to_max_seqs = pad_to_max_seqs
        self.atoms_per_window_queries = atoms_per_window_queries
        self.min_dist = min_dist
        self.max_dist = max_dist
        self.num_bins = num_bins
        self.binder_pocket_conditioned_prop = binder_pocket_conditioned_prop
        self.contact_conditioned_prop = contact_conditioned_prop
        self.binder_pocket_cutoff_min = binder_pocket_cutoff_min
        self.binder_pocket_cutoff_max = binder_pocket_cutoff_max
        self.binder_pocket_sampling_geometric_p = binder_pocket_sampling_geometric_p
        self.return_symmetries = return_symmetries
        self.compute_affinity = compute_affinity
        # ``embeddings_dir`` is retained as a global fallback for old configs.
        self.embeddings_dirs = [d.embeddings_dir or embeddings_dir for d in datasets]
        # Per-sample reference losses and family ids, loaded once per dataset.  Both
        # are optional; missing files leave the group-DRO term on absolute losses and
        # on stream-level groups, which is the pre-v7 behaviour.
        self.theta0_losses, self.family_maps = [], []
        for d in datasets:
            t0 = None
            if getattr(d, "theta0_loss_path", None):
                with open(d.theta0_loss_path) as fh:
                    t0 = {k: float(v) for k, v in json.load(fh).items()}
                print(f"[theta0] {len(t0)} reference losses from {d.theta0_loss_path}",
                      flush=True)
            self.theta0_losses.append(t0)
            fm = None
            if getattr(d, "family_map_path", None):
                with open(d.family_map_path) as fh:
                    fm = {k: int(v) for k, v in json.load(fh).items()}
                print(f"[family] {len(fm)} ids ({len(set(fm.values()))} families) "
                      f"from {d.family_map_path}", flush=True)
            self.family_maps.append(fm)
        self.samples = []
        for dataset in datasets:
            records = dataset.manifest.records
            if overfit is not None:
                records = records[:overfit]
            iterator = dataset.sampler.sample(records, np.random)
            self.samples.append(iterator)

        # Initialize affinity cropper if needed
        if self.compute_affinity:
            self.affinity_cropper = AffinityCropper()

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        """One sample, with the data stream held fixed for a whole batch.

        The stream used to be drawn per sample, so at batch_size=5 with a 0.5/0.5 mix
        15 of 16 batches held both target and source records -- while group-DRO,
        distillation and A-GEM label a batch by its first record.  A DataLoader worker
        (or the main process) builds each batch by calling this batch_size times in a
        row, so counting successful returns keeps the stream constant within a batch;
        exposure is still prob per stream in expectation.  Retries after a load
        failure go to _getitem_impl and do not advance the count.
        """
        if getattr(self, "_batch_ds", None) is None:
            self._batch_ds = int(np.random.choice(len(self.datasets), p=self.probs))
        features = self._getitem_impl(idx)
        self._slot = getattr(self, "_slot", 0) + 1
        if self._slot % max(int(getattr(self, "batch_size", 1)), 1) == 0:
            self._batch_ds = None
        return features

    def _getitem_impl(self, idx: int) -> dict[str, Tensor]:
        """Get an item from the dataset.

        Parameters
        ----------
        idx : int
            The data index.

        Returns
        -------
        dict[str, Tensor]
            The sampled data features.

        """
        # Pick a random dataset
        dataset_idx = self._batch_ds
        dataset = self.datasets[dataset_idx]

        # Get a sample from the dataset
        sample: Sample = next(self.samples[dataset_idx])

        # Get the structure
        try:
            input_data = load_input(
                sample.record,
                dataset.target_dir,
                dataset.msa_dir,
                dataset.mol_dir,
                dataset.extra_mols_dir,
            )
        except Exception as e:
            print(
                f"Failed to load input for {sample.record.id} with error {e}. Skipping."
            )
            return self._getitem_impl(idx)

        # Tokenize structure
        try:
            tokenized = dataset.tokenizer.tokenize(input_data)
        except Exception as e:
            print(f"Tokenizer failed on {sample.record.id} with error {e}. Skipping.")
            return self._getitem_impl(idx)

        # Compute crop
        try:
            if self.compute_affinity:
                # Use affinity cropper for affinity training
                tokenized = self.affinity_cropper.crop(
                    tokenized,
                    max_atoms=self.max_atoms,
                    max_tokens=self.max_tokens,
                )
            elif self.max_tokens is not None:
                # Use regular cropper
                tokenized = dataset.cropper.crop(
                    tokenized,
                    max_atoms=self.max_atoms,
                    max_tokens=self.max_tokens,
                    random=np.random,
                    chain_id=sample.chain_id,
                    interface_id=sample.interface_id,
                )
        except Exception as e:
            print(f"Cropper failed on {sample.record.id} with error {e}. Skipping.")
            return self._getitem_impl(idx)

        # Check if there are tokens
        if len(tokenized.tokens) == 0:
            msg = "No tokens in cropped structure."
            raise ValueError(msg)

        # Load molecules
        try:
            molecules = {}
            molecules.update(self.canonicals)
            molecules.update(input_data.extra_mols)
            mol_names = set(tokenized.tokens["res_name"].tolist())
            mol_names = mol_names - set(molecules.keys())
            molecules.update(load_molecules(dataset.mol_dir, list(mol_names)))
        except Exception as e:
            print(
                f"Molecule loading failed for {sample.record.id} with error {e}. Skipping."
            )
            return self._getitem_impl(idx)

        # Create random generator.
        #
        # default_rng() with no argument draws fresh entropy on every call, so the
        # featuriser's randomness differs between two runs over the same records.  In
        # training that is wanted.  In prediction it is not: two runs of the same
        # checkpoint disagree by ~1e-2 per record, which leaves the pooled metrics
        # untouched (<1e-3) but moves the per-family median by up to 0.05, because a
        # family of ten records is a small sample.  With RPR_FEATS_SEED set, the
        # generator becomes a deterministic function of that value and the record id, so
        # prediction repeats exactly; scripts/eval/predict.sh sets it.  Training leaves
        # it unset, as the published runs did.
        # The featuriser draws from two generators, and both have to be pinned: this one,
        # which picks the reference conformer, and torch's global generator, which
        # center_random_augmentation() uses to apply a random roto-translation to that
        # conformer (featurizerv2.py).  The rotation is the one that matters -- it moves
        # ref_pos by whole angstroms and is the only feature that differs between two
        # fetches of the same record.
        _feats_seed = os.environ.get("RPR_FEATS_SEED")
        if _feats_seed is None:
            random = np.random.default_rng()
        else:
            _h = hashlib.sha256(f"{_feats_seed}:{sample.record.id}".encode()).hexdigest()
            random = np.random.default_rng(int(_h[:16], 16))
            torch.manual_seed(int(_h[16:30], 16))

        # Compute features
        try:
            features = dataset.featurizer.process(
                tokenized,
                molecules=molecules,
                random=random,
                # The inference-side featuriser is called with training=False.
                # Setting PRED_INFER_FEATS=1 matches that here, which is only used to
                # diagnose systematic differences between the cached-embedding path and
                # `boltz predict`.  The default behaviour is unchanged.
                training=(__import__('os').environ.get('PRED_INFER_FEATS') != '1'),
                max_atoms=self.max_atoms if self.pad_to_max_atoms else None,
                max_tokens=self.max_tokens if self.pad_to_max_tokens else None,
                max_seqs=self.max_seqs,
                pad_to_max_seqs=self.pad_to_max_seqs,
                atoms_per_window_queries=self.atoms_per_window_queries,
                min_dist=self.min_dist,
                max_dist=self.max_dist,
                num_bins=self.num_bins,
                compute_symmetries=self.return_symmetries,
                binder_pocket_conditioned_prop=self.binder_pocket_conditioned_prop,
                contact_conditioned_prop=self.contact_conditioned_prop,
                binder_pocket_cutoff_min=self.binder_pocket_cutoff_min,
                binder_pocket_cutoff_max=self.binder_pocket_cutoff_max,
                binder_pocket_sampling_geometric_p=self.binder_pocket_sampling_geometric_p,
                compute_affinity=self.compute_affinity,
                compute_frames=True,
                # Inference passes compute_constraint_features=True; setting 1 matches
                # it, for diagnosis only.  The default is unchanged.
                compute_constraint_features=(
                    __import__('os').environ.get('PRED_CONSTRAINT_FEATS') == '1'),
            )

            # Add symmetries if needed
            if self.return_symmetries and self.symmetries:
                features["chain_symmetries"] = self.symmetries.get(
                    sample.record.id, {}
                ).get("chain_symmetries", [])
                features["amino_acids_symmetries"] = self.symmetries.get(
                    sample.record.id, {}
                ).get("amino_acids_symmetries", [])
                features["ligand_symmetries"] = self.symmetries.get(
                    sample.record.id, {}
                ).get("ligand_symmetries", [])

        except Exception as e:
            print(f"Featurizer failed on {sample.record.id} with error {e}. Skipping.")
            return self._getitem_impl(idx)

        features["record_id"] = sample.record.id  # Add record ID
        # group_id 0 is reserved for the target stream; source groups start at 1.
        # With a family map the source side is grouped by protein family, so the
        # worst-group term ranges over families rather than over the two or three
        # data streams that happen to be configured.
        fam = self.family_maps[dataset_idx] if dataset_idx < len(self.family_maps) else None
        if fam is not None:   # any stream with a family map (A2: the target)
            features["group_id"] = 1 + int(fam.get(sample.record.id, 0))
        else:
            features["group_id"] = int(dataset_idx)
        t0 = self.theta0_losses[dataset_idx] if dataset_idx < len(self.theta0_losses) else None
        if t0 is not None:
            v = t0.get(sample.record.id)
            if v is not None:
                features["theta0_loss"] = float(v)
        embeddings_dir = self.embeddings_dirs[dataset_idx]
        if embeddings_dir is not None:
            embeddings_path = embeddings_dir / f"embeddings_{sample.record.id}.npz"
            if embeddings_path.exists():
                try:
                    embeddings = np.load(embeddings_path)
                    features["precomputed_s"] = torch.from_numpy(embeddings["s"])
                    features["precomputed_z"] = torch.from_numpy(embeddings["z"])
                    if getattr(self, "crop_embeddings", True):
                        self._crop_embeddings(features)
                except Exception as e:  # corrupt/truncated npz -> draw another sample
                    print(f"Corrupt embeddings {embeddings_path}: {e}. Skipping.", flush=True)
                    return self._getitem_impl(idx)
        return features

    @staticmethod
    def _crop_embeddings(features: dict) -> None:
        """Crop the cached trunk embeddings to this record's affinity crop, in place.

        The cache holds s/z for the whole complex (z is N x N x 128, ~1 GB at N=1500)
        and the model used to crop on the GPU.  Carried uncropped, every batch sat in
        worker queues and pinned memory at full size -- 80 GB PSS in one rank's main
        process, host OOM with four ranks on a 515 GB node.  After cropping,
        original_token_indices is rewritten to 0..n-1 so the model's own crop reduces
        to selecting this block; its result is unchanged.
        """
        if "original_token_indices" not in features or "token_pad_mask" not in features:
            return
        m = features["token_pad_mask"].bool()
        idx = features["original_token_indices"][m].long()
        z = features["precomputed_z"]
        s = features["precomputed_s"]
        if z.dim() == 4:                     # [1, N, N, C]
            z = z[:, idx][:, :, idx]
        elif z.dim() == 3:                   # [N, N, C]
            z = z[idx][:, idx]
        else:
            return
        if s.dim() == 3:
            s = s[:, idx]
        elif s.dim() == 2:
            s = s[idx]
        oti = features["original_token_indices"].clone()
        oti[m] = torch.arange(int(m.sum()), dtype=oti.dtype)
        features["precomputed_z"] = z.contiguous()
        features["precomputed_s"] = s.contiguous()
        features["original_token_indices"] = oti

    def __len__(self) -> int:
        """Get the length of the dataset.

        Returns
        -------
        int
            The length of the dataset.

        """
        return self.samples_per_epoch


class ValidationDataset(torch.utils.data.Dataset):
    """Base iterable dataset."""

    def __init__(
        self,
        datasets: list[Dataset],
        seed: int,
        symmetries: dict,
        canonicals: dict,
        max_atoms: Optional[int] = None,
        max_tokens: Optional[int] = None,
        max_seqs: Optional[int] = None,
        pad_to_max_atoms: bool = False,
        pad_to_max_tokens: bool = False,
        pad_to_max_seqs: bool = False,
        atoms_per_window_queries: int = 32,
        min_dist: float = 2.0,
        max_dist: float = 22.0,
        num_bins: int = 64,
        overfit: Optional[int] = None,
        crop_validation: bool = False,
        return_symmetries: Optional[bool] = False,
        binder_pocket_conditioned_prop: Optional[float] = 0.0,
        contact_conditioned_prop: Optional[float] = 0.0,
        binder_pocket_cutoff_min: Optional[float] = 4.0,
        binder_pocket_cutoff_max: Optional[float] = 20.0,
        compute_affinity: bool = False,
        embeddings_dir: Optional[Path] = None,
    ) -> None:
        """Initialize the validation dataset."""
        super().__init__()
        self.datasets = datasets
        self.max_atoms = max_atoms
        self.max_tokens = max_tokens
        self.max_seqs = max_seqs
        self.seed = seed
        self.symmetries = symmetries
        self.canonicals = canonicals
        self.random = np.random if overfit else np.random.RandomState(self.seed)
        self.pad_to_max_tokens = pad_to_max_tokens
        self.pad_to_max_atoms = pad_to_max_atoms
        self.pad_to_max_seqs = pad_to_max_seqs
        self.overfit = overfit
        self.crop_validation = crop_validation
        self.atoms_per_window_queries = atoms_per_window_queries
        self.min_dist = min_dist
        self.max_dist = max_dist
        self.num_bins = num_bins
        self.return_symmetries = return_symmetries
        self.binder_pocket_conditioned_prop = binder_pocket_conditioned_prop
        self.contact_conditioned_prop = contact_conditioned_prop
        self.binder_pocket_cutoff_min = binder_pocket_cutoff_min
        self.binder_pocket_cutoff_max = binder_pocket_cutoff_max
        self.compute_affinity = compute_affinity
        self.embeddings_dir = embeddings_dir

        # Initialize affinity cropper if needed
        if self.compute_affinity:
            self.affinity_cropper = AffinityCropper()

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        """Get an item from the dataset.

        Parameters
        ----------
        idx : int
            The data index.

        Returns
        -------
        dict[str, Tensor]
            The sampled data features.

        """
        # Pick dataset based on idx
        dataset_idx = 0
        for dataset in self.datasets:
            size = len(dataset.manifest.records)
            if self.overfit is not None:
                size = min(size, self.overfit)
            if idx < size:
                break
            idx -= size
            dataset_idx += 1

        # Get a sample from the dataset
        record = dataset.manifest.records[idx]

        # Get the structure
        try:
            input_data = load_input(
                record,
                dataset.target_dir,
                dataset.msa_dir,
                dataset.mol_dir,
                dataset.extra_mols_dir,
            )
        except Exception as e:
            print(f"Failed to load input for {record.id} with error {e}. Skipping.")
            # return self.__getitem__(0)
            # Try next sample instead of recursively calling with 0
            return self.__getitem__((idx + 1) % len(self))

        # Tokenize structure
        try:
            tokenized = dataset.tokenizer.tokenize(input_data)
        except Exception as e:
            print(f"Tokenizer failed on {record.id} with error {e}. Skipping.")
            return self.__getitem__(0)

        # Compute crop
        try:
            if self.compute_affinity:
                # Use affinity cropper for affinity validation
                tokenized = self.affinity_cropper.crop(
                    tokenized,
                    max_atoms=self.max_atoms,
                    max_tokens=self.max_tokens,
                )
            elif self.crop_validation and (self.max_tokens is not None):
                # Use regular cropper
                tokenized = dataset.cropper.crop(
                    tokenized,
                    max_tokens=self.max_tokens,
                    random=self.random,
                    max_atoms=self.max_atoms,
                )
        except Exception as e:
            print(f"Cropper failed on {record.id} with error {e}. Skipping.")
            return self.__getitem__(0)

        # Check if there are tokens
        if len(tokenized.tokens) == 0:
            msg = "No tokens in cropped structure."
            raise ValueError(msg)

        # Load molecules
        try:
            molecules = {}
            molecules.update(self.canonicals)
            molecules.update(input_data.extra_mols)
            mol_names = set(tokenized.tokens["res_name"].tolist())
            mol_names = mol_names - set(molecules.keys())
            molecules.update(load_molecules(dataset.mol_dir, list(mol_names)))
        except Exception as e:
            print(f"Molecule loading failed for {record.id} with error {e}. Skipping.")
            return self.__getitem__(0)

        # Create random generator with fixed seed for validation
        random = np.random.default_rng(self.seed)

        # Compute features
        try:
            pad_atoms = self.crop_validation and self.pad_to_max_atoms
            pad_tokens = self.crop_validation and self.pad_to_max_tokens

            features = dataset.featurizer.process(
                tokenized,
                molecules=molecules,
                random=random,
                training=False,
                max_atoms=self.max_atoms if pad_atoms else None,
                max_tokens=self.max_tokens if pad_tokens else None,
                max_seqs=self.max_seqs,
                pad_to_max_seqs=self.pad_to_max_seqs,
                atoms_per_window_queries=self.atoms_per_window_queries,
                min_dist=self.min_dist,
                max_dist=self.max_dist,
                num_bins=self.num_bins,
                compute_symmetries=self.return_symmetries,
                binder_pocket_conditioned_prop=self.binder_pocket_conditioned_prop,
                contact_conditioned_prop=self.contact_conditioned_prop,
                binder_pocket_cutoff_min=self.binder_pocket_cutoff_min,
                binder_pocket_cutoff_max=self.binder_pocket_cutoff_max,
                binder_pocket_sampling_geometric_p=1.0,  # this will only sample a single pocket token
                only_ligand_binder_pocket=True,
                compute_affinity=self.compute_affinity,
                compute_frames=True,
            )

            # Add symmetries if needed
            if self.return_symmetries and self.symmetries:
                features["chain_symmetries"] = self.symmetries.get(record.id, {}).get(
                    "chain_symmetries", []
                )
                features["amino_acids_symmetries"] = self.symmetries.get(
                    record.id, {}
                ).get("amino_acids_symmetries", [])
                features["ligand_symmetries"] = self.symmetries.get(record.id, {}).get(
                    "ligand_symmetries", []
                )
        except Exception as e:
            print(f"Featurizer failed on {record.id} with error {e}. Skipping.")
            return self.__getitem__(0)

        features["idx_dataset"] = torch.tensor(dataset_idx, dtype=torch.long)
        features["record_id"] = record.id
        # Replay datasets can reuse record basenames while keeping embeddings
        # in different roots. Validation must therefore follow the selected
        # dataset just like TrainingDataset does, with the global directory as
        # a backwards-compatible fallback.
        embeddings_dir = dataset.embeddings_dir or self.embeddings_dir
        if embeddings_dir is not None:
            embeddings_path = embeddings_dir / f"embeddings_{record.id}.npz"
            if embeddings_path.exists():
                try:
                    embeddings = np.load(embeddings_path)
                    features["precomputed_s"] = torch.from_numpy(embeddings["s"])
                    features["precomputed_z"] = torch.from_numpy(embeddings["z"])
                except Exception as e:  # corrupt npz -> next val sample
                    print(f"Corrupt val embeddings {embeddings_path}: {e}. Skipping.", flush=True)
                    return self.__getitem__((idx + 1) % len(self))

        return features

    def __len__(self) -> int:
        """Get the length of the dataset.

        Returns
        -------
        int
            The length of the dataset.

        """
        if self.overfit is not None:
            length = sum(len(d.manifest.records[: self.overfit]) for d in self.datasets)
        else:
            length = sum(len(d.manifest.records) for d in self.datasets)

        return length


class BoltzTrainingDataModule(pl.LightningDataModule):
    """DataModule for boltz v2 with affinity support."""

    def __init__(self, cfg: DataConfig) -> None:
        """Initialize the DataModule.

        Parameters
        ----------
        config : DataConfig
            The data configuration.

        """
        super().__init__()
        self.cfg = cfg

        assert self.cfg.val_batch_size == 1, "Validation only works with batch size=1."

        # Load symmetries
        symmetries = get_symmetries(cfg.symmetries) if cfg.symmetries is not None else {}

        # Load canonical molecules
        canonicals = load_canonicals(cfg.mol_dir)

        # Load datasets
        train: list[Dataset] = []
        val: list[Dataset] = []

        for data_config in cfg.datasets:
            # Set target_dir
            target_dir = Path(data_config.target_dir)
            msa_dir = Path(data_config.msa_dir)
            mol_dir = Path(data_config.mol_dir)
            extra_mols_dir = Path(data_config.extra_mols_dir)

            # Load manifest
            if data_config.manifest_path is not None:
                path = Path(data_config.manifest_path)
            else:
                path = target_dir / "manifest.json"
            manifest: Manifest = Manifest.load(path)

            # Split records if given
            if data_config.split is not None:
                with Path(data_config.split).open("r") as f:
                    split = {x.lower() for x in f.read().splitlines()}

                train_records = []
                val_records = []
                for record in manifest.records:
                    if record.id.lower() in split:
                        val_records.append(record)
                    else:
                        train_records.append(record)
            else:
                train_records = manifest.records
                val_records = []

            # Filter training records
            train_records = [
                record
                for record in train_records
                if all(f.filter(record) for f in cfg.filters)
            ]
            # Filter training records
            if data_config.filters is not None:
                train_records = [
                    record
                    for record in train_records
                    if all(f.filter(record) for f in data_config.filters)
                ]

            # Create train dataset
            train_manifest = Manifest(train_records)
            train.append(
                Dataset(
                    target_dir,
                    msa_dir,
                    mol_dir,
                    extra_mols_dir,
                    train_manifest,
                    data_config.prob,
                    data_config.sampler,
                    data_config.cropper,
                    cfg.tokenizer,
                    cfg.featurizer,
                    Path(data_config.embeddings_dir)
                    if data_config.embeddings_dir
                    else None,
                    theta0_loss_path=getattr(data_config, "theta0_loss_path", None),
                    family_map_path=getattr(data_config, "family_map_path", None),
                )
            )

            # Create validation dataset
            if val_records:
                val_manifest = Manifest(val_records)
                val.append(
                    Dataset(
                        target_dir,
                        msa_dir,
                        mol_dir,
                        extra_mols_dir,
                        val_manifest,
                        data_config.prob,
                        data_config.sampler,
                        data_config.cropper,
                        cfg.tokenizer,
                        cfg.featurizer,
                        Path(data_config.embeddings_dir)
                        if data_config.embeddings_dir
                        else None,
                    )
                )

        # Print dataset sizes
        for dataset in train:
            dataset: Dataset
            print(f"Training dataset size: {len(dataset.manifest.records)}")

        for dataset in val:
            dataset: Dataset
            print(f"Validation dataset size: {len(dataset.manifest.records)}")

        # Create wrapper datasets
        self._train_set = TrainingDataset(
            datasets=train,
            samples_per_epoch=cfg.samples_per_epoch,
            max_atoms=cfg.max_atoms,
            max_tokens=cfg.max_tokens,
            max_seqs=cfg.max_seqs,
            pad_to_max_atoms=cfg.pad_to_max_atoms,
            pad_to_max_tokens=cfg.pad_to_max_tokens,
            pad_to_max_seqs=cfg.pad_to_max_seqs,
            symmetries=symmetries,
            canonicals=canonicals,
            atoms_per_window_queries=cfg.atoms_per_window_queries,
            min_dist=cfg.min_dist,
            max_dist=cfg.max_dist,
            num_bins=cfg.num_bins,
            overfit=cfg.overfit,
            binder_pocket_conditioned_prop=cfg.train_binder_pocket_conditioned_prop,
            contact_conditioned_prop=cfg.contact_conditioned_prop,
            binder_pocket_cutoff_min=cfg.binder_pocket_cutoff_min,
            binder_pocket_cutoff_max=cfg.binder_pocket_cutoff_max,
            binder_pocket_sampling_geometric_p=cfg.binder_pocket_sampling_geometric_p,
            return_symmetries=cfg.return_train_symmetries,
            compute_affinity=cfg.compute_affinity,
            embeddings_dir=Path(cfg.embeddings_dir) if cfg.embeddings_dir else None,
        )
        # lets TrainingDataset hold the stream fixed per batch
        self._train_set.batch_size = cfg.batch_size
        self._val_set = ValidationDataset(
            datasets=train if cfg.overfit is not None else val,
            seed=cfg.random_seed,
            max_atoms=cfg.max_atoms,
            max_tokens=cfg.max_tokens,
            max_seqs=cfg.max_seqs,
            pad_to_max_atoms=cfg.pad_to_max_atoms,
            pad_to_max_tokens=cfg.pad_to_max_tokens,
            pad_to_max_seqs=cfg.pad_to_max_seqs,
            symmetries=symmetries,
            canonicals=canonicals,
            atoms_per_window_queries=cfg.atoms_per_window_queries,
            min_dist=cfg.min_dist,
            max_dist=cfg.max_dist,
            num_bins=cfg.num_bins,
            overfit=cfg.overfit,
            crop_validation=cfg.crop_validation,
            return_symmetries=cfg.return_val_symmetries,
            binder_pocket_conditioned_prop=cfg.val_binder_pocket_conditioned_prop,
            contact_conditioned_prop=cfg.contact_conditioned_prop,
            binder_pocket_cutoff_min=cfg.binder_pocket_cutoff_min,
            binder_pocket_cutoff_max=cfg.binder_pocket_cutoff_max,
            compute_affinity=cfg.compute_affinity,
            embeddings_dir=Path(cfg.embeddings_dir) if cfg.embeddings_dir else None,
        )

        # Store for validation group mapping (needed for Boltz2 validators)
        self.val_group_mapper = {}

    def setup(self, stage: Optional[str] = None) -> None:
        """Run the setup for the DataModule.

        Parameters
        ----------
        stage : str, optional
            The stage, one of 'fit', 'validate', 'test'.

        """
        return

    def train_dataloader(self) -> DataLoader:
        """Get the training dataloader.

        Returns
        -------
        DataLoader
            The training dataloader.

        """
        return DataLoader(
            self._train_set,
            batch_size=self.cfg.batch_size,
            num_workers=self.cfg.num_workers,
            pin_memory=self.cfg.pin_memory,
            shuffle=False,
            collate_fn=collate,
        )

    def val_dataloader(self) -> DataLoader:
        """Get the validation dataloader.

        Returns
        -------
        DataLoader
            The validation dataloader.

        """
        return DataLoader(
            self._val_set,
            batch_size=self.cfg.val_batch_size,
            num_workers=self.cfg.num_workers,
            pin_memory=self.cfg.pin_memory,
            shuffle=False,
            collate_fn=collate,
        )
