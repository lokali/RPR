"""LwF-style output distillation CL baseline for the affinity head.

Teacher = frozen snapshot of the (pretrained) affinity module(s), taken lazily at
the first training forward, AFTER the checkpoint weights are loaded. On source
(old-task) samples the student's affinity predictions are pulled toward the
teacher's outputs, preserving source behaviour without needing source labels
[Li & Hoiem, "Learning without Forgetting", 2017].
"""
import copy

import torch
import torch.nn.functional as F


class OutputDistiller:
    def __init__(self, lam: float = 1.0):
        self.lam = float(lam)
        self.teacher1 = None
        self.teacher2 = None
        self.teacher = None
        self.ready = False

    def snapshot(self, model):
        """Freeze a deep copy of the current affinity module(s) as the teacher."""
        if model.affinity_ensemble:
            self.teacher1 = copy.deepcopy(model.affinity_module1).eval()
            self.teacher2 = copy.deepcopy(model.affinity_module2).eval()
            for p in self.teacher1.parameters():
                p.requires_grad_(False)
            for p in self.teacher2.parameters():
                p.requires_grad_(False)
        else:
            self.teacher = copy.deepcopy(model.affinity_module).eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        self.ready = True

    @torch.no_grad()
    def teacher_pred(self, ensemble, *, s_inputs, z, x_pred, feats, use_kernels):
        if ensemble:
            o1 = self.teacher1(s_inputs=s_inputs, z=z, x_pred=x_pred,
                               feats=feats, multiplicity=1, use_kernels=use_kernels)
            o2 = self.teacher2(s_inputs=s_inputs, z=z, x_pred=x_pred,
                               feats=feats, multiplicity=1, use_kernels=use_kernels)
            return o1["affinity_pred_value"].detach(), o2["affinity_pred_value"].detach()
        o = self.teacher(s_inputs=s_inputs, z=z, x_pred=x_pred,
                         feats=feats, multiplicity=1, use_kernels=use_kernels)
        return o["affinity_pred_value"].detach(), None

    def kd_loss(self, out, ensemble):
        """MSE(student, teacher) over affinity predictions. None if unavailable."""
        if ensemble:
            if "affinity_pred_teacher1" not in out:
                return None
            l = F.mse_loss(out["affinity_pred_value1"], out["affinity_pred_teacher1"]) \
                + F.mse_loss(out["affinity_pred_value2"], out["affinity_pred_teacher2"])
        else:
            if "affinity_pred_teacher" not in out:
                return None
            l = F.mse_loss(out["affinity_pred_value"], out["affinity_pred_teacher"])
        return self.lam * l
