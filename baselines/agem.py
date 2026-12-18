"""A-GEM (Averaged Gradient Episodic Memory) CL baseline [Chaudhry et al. 2019].

Keeps a small episodic memory of source (old-task) samples. Before each optimizer
step, the current gradient g (already populated by Lightning's backward) is checked
against a reference gradient g_ref computed on a random memory batch. If they
conflict (<g, g_ref> < 0), g is projected to remove the conflicting component:

    g_tilde = g - (<g, g_ref> / <g_ref, g_ref>) * g_ref

so the update never increases the loss on the source memory. Otherwise g is kept.
"""
import random
from collections import deque

import torch


class AGEMMemory:
    def __init__(self, capacity: int = 32):
        self.buf = deque(maxlen=int(capacity))

    def add(self, batch):
        # store a detached CPU copy so GPU memory is not held hostage
        cpu = {}
        for k, v in batch.items():
            cpu[k] = v.detach().to("cpu") if torch.is_tensor(v) else v
        self.buf.append(cpu)

    def sample(self):
        return random.choice(self.buf) if self.buf else None

    def __len__(self):
        return len(self.buf)


class GroupAGEMMemory:
    """Per-proxy-group episodic memory for Group-Robust A-GEM (ours).

    Vanilla A-GEM averages ALL source samples into one reference gradient, so a
    single easy proxy can dominate and a hard proxy still gets forgotten. We keep
    a SEPARATE memory per proxy group (e.g. small-molecule vs big-set source) and,
    at each step, project the target gradient against the WORST-conflicting group
    -- the multi-proxy / worst-group idea, realised through A-GEM's projection.
    """
    def __init__(self, capacity: int = 32):
        self.bufs = {}          # group_id -> deque
        self.capacity = int(capacity)

    def add(self, batch, gid):
        gid = int(gid)
        if gid not in self.bufs:
            self.bufs[gid] = deque(maxlen=self.capacity)
        cpu = {k: (v.detach().to("cpu") if torch.is_tensor(v) else v)
               for k, v in batch.items()}
        self.bufs[gid].append(cpu)

    def groups(self):
        return [g for g, b in self.bufs.items() if len(b) > 0]

    def sample(self, gid):
        b = self.bufs.get(int(gid))
        return random.choice(b) if b else None

    def total(self):
        return sum(len(b) for b in self.bufs.values())

    def __len__(self):
        return self.total()


def project(grad, grad_ref):
    """A-GEM projection. grad/grad_ref: dict name->tensor. Returns projected grad
    dict and the dot product (for logging). In-place safe (returns new tensors)."""
    dot = torch.zeros((), device=next(iter(grad.values())).device)
    ref_sq = torch.zeros_like(dot)
    for n, gr in grad_ref.items():
        if n in grad:
            dot = dot + (grad[n] * gr).sum()
            ref_sq = ref_sq + (gr * gr).sum()
    if dot.item() >= 0 or ref_sq.item() <= 0:
        return grad, dot.item()
    coef = dot / ref_sq
    proj = {n: (grad[n] - coef * grad_ref[n] if n in grad_ref else grad[n])
            for n in grad}
    return proj, dot.item()
