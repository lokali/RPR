"""
This module implements the loss functions described in the Boltz-2 paper:
- Huber loss for continuous affinity values (both absolute and pairwise)
- Focal loss for binary binder/decoy classification
- Pairwise difference loss within assays for relative ranking
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple
from itertools import combinations


class FocalLoss(nn.Module):
    """
    Focal Loss for binary classification with class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    This addresses the class imbalance between binders and decoys
    by down-weighting easy examples.
    """

    def __init__(
            self,
            alpha: float = 0.25,
            gamma: float = 2.0,
            reduction: str = 'mean'
    ):
        """
        Args:
            alpha: Weighting factor for the positive class (binders)
            gamma: Focusing parameter - higher values focus more on hard examples
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
            self,
            logits: torch.Tensor,
            targets: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
            weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            logits: [B]
            targets: [B]
            mask: [B]
            weights: [B]
        """
        probs = torch.sigmoid(logits)

        # Compute cross-entropy
        ce_loss = F.binary_cross_entropy_with_logits(
            logits, targets, reduction='none'
        )

        # Compute focal weight
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma

        # Apply alpha weighting
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        loss = alpha_t * focal_weight * ce_loss

        # Apply mask
        if mask is not None:
            loss = loss * mask.float()

        # Apply sample weights
        if weights is not None:
            loss = loss * weights

        if self.reduction == 'none':
            return loss
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # mean
            if mask is not None:
                return loss.sum() / (mask.sum().clamp(min=1))
            return loss.mean()


class HuberAffinityLoss(nn.Module):
    """
    Huber loss for robust affinity regression.
    """

    def __init__(
            self,
            delta: float = 0.5,
            reduction: str = 'mean'
    ):
        """
        Args:
            delta: Threshold at which to switch from quadratic to linear loss
        """
        super().__init__()
        self.delta = delta
        self.reduction = reduction

    def forward(
            self,
            predictions: torch.Tensor,
            targets: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
            weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute Huber loss.

        Args:
            predictions: [B]
            targets: [B]
            mask: [B]
            weights: [B]
        """
        loss = F.huber_loss(
            predictions, targets,
            reduction='none',
            delta=self.delta
        )

        if mask is not None:
            loss = loss * mask.float()

        if weights is not None:
            loss = loss * weights

        if self.reduction == 'none':
            return loss
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # mean
            if mask is not None:
                return loss.sum() / (mask.sum().clamp(min=1))
            return loss.mean()


class PairwiseDifferenceLoss(nn.Module):
    """
    Pairwise difference loss for relative affinity ranking within assays.

    As described in the Boltz-2 paper, this loss computes differences between
    pairs of compounds within the same assay if assay id is given in the input yaml files.

    - Relative rankings are more robust than absolute values across assays
    """
    def __init__(
            self,
            delta: float = 1.0,
            max_pairs_per_assay: int = 50,
            reduction: str = 'mean'
    ):
        """
        Args:
            delta: Huber loss threshold
            max_pairs_per_assay: Maximum pairs to sample per assay to limit compute
            reduction: 'none', 'mean', or 'sum'
        """
        super().__init__()
        self.huber = HuberAffinityLoss(delta=delta, reduction='none')
        self.max_pairs_per_assay = max_pairs_per_assay
        self.reduction = reduction

    def forward(
            self,
            predictions: torch.Tensor,
            targets: torch.Tensor,
            assay_ids: list,
            mask: Optional[torch.Tensor] = None,
            weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            predictions: [B]
            targets: [B]
            assay_ids: List of assay identifiers for grouping
            mask: [B]
            weights: [B]
        """
        device = predictions.device

        # Group indices by assay
        assay_groups: Dict[str, list] = {}
        for i, aid in enumerate(assay_ids):
            if aid is None:
                continue
            if mask is not None and not mask[i]:
                continue
            if aid not in assay_groups:
                assay_groups[aid] = []
            assay_groups[aid].append(i)

        # Compute pairwise losses
        all_pair_losses = []
        all_pair_weights = []

        for assay_id, indices in assay_groups.items():
            if len(indices) < 2:
                continue

            # Generate pairs (limit to max_pairs_per_assay)
            pairs = list(combinations(indices, 2))
            if len(pairs) > self.max_pairs_per_assay:
                print("The number of pairs is more than the maximum allowed")
                # Random subsample
                perm = torch.randperm(len(pairs))[:self.max_pairs_per_assay]
                pairs = [pairs[i] for i in perm.tolist()]

            for i, j in pairs:
                # Predicted difference
                pred_diff = predictions[i] - predictions[j]
                # Target difference
                target_diff = targets[i] - targets[j]

                # Huber loss on the difference
                pair_loss = self.huber(
                    pred_diff.unsqueeze(0),
                    target_diff.unsqueeze(0)
                )
                all_pair_losses.append(pair_loss)

                # Average weights of the pair
                if weights is not None:
                    pair_weight = (weights[i] + weights[j]) / 2
                else:
                    pair_weight = torch.tensor(1.0, device=device)
                all_pair_weights.append(pair_weight)

        if len(all_pair_losses) == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        pair_losses = torch.stack(all_pair_losses)
        pair_weights = torch.stack(all_pair_weights)

        weighted_losses = pair_losses * pair_weights

        if self.reduction == 'none':
            return weighted_losses
        elif self.reduction == 'sum':
            return weighted_losses.sum()
        else:  # mean
            return weighted_losses.sum() / pair_weights.sum().clamp(min=1e-8)

# Main affinity loss function

def affinity_loss(
        output: Dict[str, torch.Tensor],
        feats: Dict[str, torch.Tensor],
        # Loss component weights
        absolute_weight: float = 1.0,
        pairwise_weight: float = 2.0,
        binary_weight: float = 1.0,
        # Huber loss parameters
        huber_delta: float = 0.5,
        # Focal loss parameters
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        # Pairwise loss parameters
        max_pairs_per_assay: int = 50,
        apply_mw_correction: bool = False,  # Disabled by default for training
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Args:
        output: Model output dict containing:
            - "affinity_pred_value": [B, 1] Predicted affinity values
            - "affinity_logits_binary": [B, 1] Binary classification logits (optional)
        feats: Batch features dict containing:
            - "affinity_target_value": [B] Ground truth affinity
            - "affinity_target_mask": [B] Mask for valid affinity labels
            - "binary_target": [B] Binary labels (optional)
            - "binary_target_mask": [B] Mask for valid binary labels (optional)
            - "affinity_mw": [B] Molecular weights
            - "assay_id": [B] or list - Assay identifiers (optional)
            - "sample_weight": [B] Confidence weights (optional)
    """
    device = list(output.values())[0].device
    loss_dict = {}
    total_loss = torch.tensor(0.0, device=device, requires_grad=True)

    if "affinity_pred_value" not in output:
        print("No affinity prediction value was found: returning affinity loss as zero")
        loss_dict['affinity_absolute_loss'] = torch.tensor(0.0, device=device)
        loss_dict['affinity_pairwise_loss'] = torch.tensor(0.0, device=device)
        loss_dict['affinity_binary_loss'] = torch.tensor(0.0, device=device)
        loss_dict['affinity_total_loss'] = torch.tensor(0.0, device=device)
        return total_loss, loss_dict

    affinity_pred = output["affinity_pred_value"]
    if affinity_pred.dim() > 1:
        affinity_pred = affinity_pred.squeeze(-1)

    binary_pred = output.get("affinity_logits_binary", None)
    if binary_pred is not None and binary_pred.dim() > 1:
        binary_pred = binary_pred.squeeze(-1)

    # Extract ground truth from feats dict
    affinity_targets = feats.get("affinity_target_value", torch.zeros_like(affinity_pred))
    affinity_mask = feats.get("affinity_target_mask", torch.zeros_like(affinity_pred)).bool()

    binary_targets = feats.get("binary_target", torch.zeros_like(affinity_pred))
    binary_mask = feats.get("binary_target_mask", torch.zeros_like(affinity_pred)).bool()

    # Get molecular weights
    mw_raw = feats.get("affinity_mw", None)
    if mw_raw is None:
        mw = torch.ones_like(affinity_pred) * 300.0  # Default MW
    elif isinstance(mw_raw, (list, tuple)):
        mw = torch.tensor(mw_raw, device=device, dtype=affinity_pred.dtype)
    else:
        # Already a tensor
        mw = mw_raw.to(device=device, dtype=affinity_pred.dtype)


    # Handle assay_ids
    assay_ids_raw = feats.get("assay_id", None)
    if assay_ids_raw is not None:
        if torch.is_tensor(assay_ids_raw):
            # Convert tensor to list
            assay_ids = [aid.item() if torch.is_tensor(aid) else aid for aid in assay_ids_raw]
        elif isinstance(assay_ids_raw, (list, tuple)):
            assay_ids = list(assay_ids_raw)
        else:
            # Single value
            assay_ids = [assay_ids_raw]
    else:
        print("assay_ids not specified")
        assay_ids = [None] * len(affinity_pred)

    sample_weights = feats.get("sample_weight", None)
    if sample_weights is not None and sample_weights.dim() == 0:
        # Scalar weight, expand to batch size
        sample_weights = sample_weights.expand(affinity_pred.shape[0])


    # Apply MW correction
    # pred_corrected = model_coef * pred + mw_coef * mw^0.3 + bias
    if apply_mw_correction:
        model_coef = 1.03525938
        mw_coef = -0.59992683
        bias = 2.83288489
        mw_transformed = mw.clamp(min=1.0) ** 0.3  # MW^0.3
        affinity_pred_corrected = (
            model_coef * affinity_pred + mw_coef * mw_transformed + bias
        )
    else:
        affinity_pred_corrected = affinity_pred

    # Initialize loss modules
    absolute_loss_fn = HuberAffinityLoss(delta=huber_delta)
    pairwise_loss_fn = PairwiseDifferenceLoss(
        delta=huber_delta,
        max_pairs_per_assay=max_pairs_per_assay
    )
    binary_loss_fn = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

    # 1. Absolute affinity loss
    if affinity_mask.any():
        abs_loss = absolute_loss_fn(
            affinity_pred_corrected,
            affinity_targets,
            mask=affinity_mask,
            weights=sample_weights
        )
        loss_dict['affinity_absolute_loss'] = abs_loss.detach()
        total_loss = total_loss + absolute_weight * abs_loss
    else:
        loss_dict['affinity_absolute_loss'] = torch.tensor(0.0, device=device)

    # 2. Pairwise difference loss (requires >= 2 samples with labels)
    if affinity_mask.sum() >= 2:
        pair_loss = pairwise_loss_fn(
            affinity_pred_corrected,
            affinity_targets,
            assay_ids,
            mask=affinity_mask,
            weights=sample_weights
        )
        loss_dict['affinity_pairwise_loss'] = pair_loss.detach()
        total_loss = total_loss + pairwise_weight * pair_loss
    else:
        loss_dict['affinity_pairwise_loss'] = torch.tensor(0.0, device=device)

    # 3. Binary classification loss (if binary predictions available)
    if binary_pred is not None and binary_mask.any():
        bin_loss = binary_loss_fn(
            binary_pred,
            binary_targets,
            mask=binary_mask,
            weights=sample_weights
        )
        loss_dict['affinity_binary_loss'] = bin_loss.detach()
        total_loss = total_loss + binary_weight * bin_loss
    else:
        loss_dict['affinity_binary_loss'] = torch.tensor(0.0, device=device)

    loss_dict['affinity_total_loss'] = total_loss.detach()

    return total_loss, loss_dict

def affinity_pointwise(
        output: Dict[str, torch.Tensor],
        feats: Dict[str, torch.Tensor],
        absolute_weight: float = 1.0,
        binary_weight: float = 1.0,
        huber_delta: float = 0.5,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """The per-record part of `affinity_loss` (absolute + binary), without pairwise.

    Returns (per_sample [B], batch_value).  batch_value reduces exactly as
    `affinity_loss` does, so `affinity_loss - batch_value` is its pairwise term with
    gradients intact.  per_sample[i] equals what `affinity_loss` returns for record i
    alone at batch size 1 -- the quantity the theta_0 cache stores -- so the RPR
    degradation per_sample - theta0 is zero at theta_0 by construction.
    """
    if "affinity_pred_value" not in output:
        return None, None
    pred = output["affinity_pred_value"]
    if pred.dim() > 1:
        pred = pred.squeeze(-1)
    bin_pred = output.get("affinity_logits_binary", None)
    if bin_pred is not None and bin_pred.dim() > 1:
        bin_pred = bin_pred.squeeze(-1)
    targets = feats.get("affinity_target_value", torch.zeros_like(pred))
    mask = feats.get("affinity_target_mask", torch.zeros_like(pred)).bool()
    bin_t = feats.get("binary_target", torch.zeros_like(pred))
    bin_m = feats.get("binary_target_mask", torch.zeros_like(pred)).bool()
    w = feats.get("sample_weight", None)
    if w is not None and w.dim() == 0:
        w = w.expand(pred.shape[0])

    per = torch.zeros_like(pred)
    batch = pred.new_zeros(())
    if mask.any():
        a = HuberAffinityLoss(delta=huber_delta, reduction='none')(pred, targets, mask=mask, weights=w)
        per = per + absolute_weight * a
        batch = batch + absolute_weight * a.sum() / mask.sum().clamp(min=1)
    if bin_pred is not None and bin_m.any():
        b = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, reduction='none')(bin_pred, bin_t, mask=bin_m, weights=w)
        per = per + binary_weight * b
        batch = batch + binary_weight * b.sum() / bin_m.sum().clamp(min=1)
    return per, batch
