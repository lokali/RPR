"""Online group-DRO for source-proxy rehearsal (ours: Robust Proxy Rehearsal).

Objective (paper): min_theta  R_T(theta) + lambda * max_g [Delta_g(theta) - eps]_+
where Delta_g = R_{Q_g}(theta) - R_{Q_g}(theta_0) is the per-proxy-group degradation
relative to the pretrained model, over source-proxy groups g.

We approximate the max over groups with Sagawa-style online group-DRO: keep an
adversarial distribution q over source groups, upweight the worst (highest-degradation)
group, and weight each source sample's degradation term by q[g]. Target (Stream B)
samples are always included with weight 1 (they form R_T). batch_size=1 friendly.

group_id convention in the batch: 0 = target (Stream B); >=1 = source-proxy groups.
Delta per sample = affinity_loss - baseline, where baseline is a cached theta_0 loss
if provided (feature 'theta0_loss'), else 0 (absolute-loss variant).
"""
import torch


class OnlineGroupDRO:
    def __init__(self, n_source_groups: int, eta: float = 0.05,
                 lam: float = 1.0, eps: float = 0.0, ema_decay: float = 0.9):
        self.n = max(int(n_source_groups), 1)
        self.q = torch.ones(self.n) / self.n   # adversarial weights over source groups
        self.eta = float(eta)
        self.lam = float(lam)
        self.eps = float(eps)
        # With 248 groups and five samples per batch, a step touches at most five of
        # them, so driving q with the instantaneous per-sample excess makes it chase
        # sampling noise rather than the worst group.  Track a per-group EMA of the
        # excess and let the adversary follow that instead.
        self.ema_decay = float(ema_decay)
        self.ema = torch.zeros(self.n)
        self.seen = torch.zeros(self.n)

    def _to(self, device):
        if self.q.device != device:
            self.q = self.q.to(device)
            self.ema = self.ema.to(device)
            self.seen = self.seen.to(device)

    def step(self, group_id: int, affinity_loss: torch.Tensor,
             baseline: float = 0.0):
        """Return the (weighted) contribution of this sample to the total loss.

        group_id == 0  -> target sample: contributes affinity_loss (weight 1).
        group_id >= 1  -> source group g=group_id-1: contributes
                          lam * n_src * q[g] * relu(Delta - eps),
                          with q updated by exponentiated gradient ascent on Delta.
        """
        if group_id == 0:
            return affinity_loss  # R_T term
        g = int(group_id) - 1
        if g < 0 or g >= self.n:
            g = min(max(g, 0), self.n - 1)
        self._to(affinity_loss.device)
        delta = affinity_loss - baseline
        excess = torch.clamp(delta - self.eps, min=0.0)
        # adversary update (detached): upweight the worst source group, driven by the
        # group's smoothed excess.  The first observation seeds the EMA directly so a
        # group is not held near zero by its initialisation.
        with torch.no_grad():
            e = excess.detach()
            if self.seen[g] == 0:
                self.ema[g] = e
                self.seen[g] = 1
            else:
                self.ema[g] = self.ema_decay * self.ema[g] + (1 - self.ema_decay) * e
            self.q[g] = self.q[g] * torch.exp(self.eta * self.ema[g])
            self.q = self.q / self.q.sum().clamp(min=1e-12)
            w = (self.lam * self.n * self.q[g]).detach()
        return w * excess

    def step_samples(self, groups: torch.Tensor, losses: torch.Tensor,
                     baselines: torch.Tensor) -> torch.Tensor:
        """Per-record RPR term for one training step.

        groups    [k] source-group index in 0..n-1 (i.e. group_id - 1)
        losses    [k] per-record affinity loss (absolute + binary)
        baselines [k] the same loss at theta_0 (zeros for the absolute variant)
        Returns mean_i lam * n * q[g_i] * relu(Delta_i - eps).

        Must be called on EVERY step on EVERY rank, with k=0 on target batches: the
        per-group excess sums and counts are all-reduced so that all ranks hold the
        same q.  Skipping the call on one rank would desynchronise the collective.
        q lives in log space; with eta=1 the multiplicative form overflows after a few
        hundred updates of a group.
        """
        dev = losses.device
        self._to(dev)
        if not hasattr(self, "logq") or self.logq.device != dev:
            self.logq = torch.log(self.q.clamp(min=1e-30)).to(dev)
        g = groups.to(dev).long().clamp(0, self.n - 1)
        excess = torch.clamp(losses - baselines - self.eps, min=0.0)
        with torch.no_grad():
            S = torch.zeros(self.n, device=dev, dtype=torch.float32)
            C = torch.zeros(self.n, device=dev, dtype=torch.float32)
            if g.numel():
                S.index_add_(0, g, excess.detach().float())
                C.index_add_(0, g, torch.ones(g.numel(), device=dev, dtype=torch.float32))
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(S)
                dist.all_reduce(C)
            hit = C > 0
            if bool(hit.any()):
                m = torch.zeros_like(S)
                m[hit] = S[hit] / C[hit]
                ema = self.ema.float()
                first = hit & (self.seen == 0)
                again = hit & (self.seen > 0)
                ema[first] = m[first]
                ema[again] = self.ema_decay * ema[again] + (1 - self.ema_decay) * m[again]
                self.ema = ema
                self.seen[hit] = 1
                self.logq[hit] = self.logq[hit] + self.eta * ema[hit]
                self.logq = self.logq - torch.logsumexp(self.logq, 0)
                self.q = torch.exp(self.logq)
        if g.numel() == 0:
            return losses.new_zeros(())
        w = (self.lam * self.n * self.q[g]).detach().to(excess.dtype)
        return (w * excess).mean()

    def weights(self):
        return self.q.detach().cpu().tolist()

    def group_excess(self):
        """Smoothed per-group degradation; groups never sampled read as None."""
        e = self.ema.detach().cpu().tolist()
        s = self.seen.detach().cpu().tolist()
        return [v if k else None for v, k in zip(e, s)]
