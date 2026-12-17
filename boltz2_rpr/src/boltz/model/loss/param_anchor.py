"""Parameter-anchoring CL baselines (L2-SP / EWC) for the affinity head.

L2-SP:  penalty = lambda * sum_i (theta_i - theta0_i)^2            [Li et al. 2018]
EWC:    penalty = lambda * sum_i F_i * (theta_i - theta0_i)^2      [Kirkpatrick 2017]
theta0 = pretrained affinity-head weights (snapshot at init). Only trainable
(affinity-head) params are anchored; the frozen trunk is untouched.
F (Fisher diagonal) is optional; if not provided, EWC reduces to L2-SP (F=1).
"""
import torch


class ParamAnchor:
    def __init__(self, model, lam: float = 1.0, fisher: dict | None = None):
        self.lam = float(lam)
        # snapshot theta0 for trainable params only (the affinity head)
        self.theta0 = {n: p.detach().clone()
                       for n, p in model.named_parameters() if p.requires_grad}
        self.fisher = fisher  # dict name->tensor, or None (=> L2-SP)

    def penalty(self, model) -> torch.Tensor:
        dev = next(model.parameters()).device
        reg = torch.zeros((), device=dev)
        for n, p in model.named_parameters():
            if not p.requires_grad or n not in self.theta0:
                continue
            diff2 = (p - self.theta0[n].to(p.device)) ** 2
            if self.fisher is not None and n in self.fisher:
                diff2 = self.fisher[n].to(p.device) * diff2
            reg = reg + diff2.sum()
        return self.lam * reg
