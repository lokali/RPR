"""Diagonal Fisher estimation for EWC, computed on the source proxy at theta_0.

EWC weights each parameter's anchor penalty by how much the source task depends on
it, F_i * (theta_i - theta0_i)^2, where L2-SP uses F_i = 1 throughout.  Without a
Fisher the two are the same algorithm -- which is what this codebase was running:
ParamAnchor was constructed without one, and its own docstring notes that EWC then
"reduces to L2-SP".

The original Fisher is defined on the source task's own data, which is unavailable
here.  We estimate it on the reconstructed proxy and label it as such: it captures
which parameters the proxy's small-molecule affinities depend on, not the original
training distribution.  For the regression head the log-likelihood is Gaussian, so
the per-sample score is the gradient of the squared error.
"""
import torch


@torch.enable_grad()
def estimate_fisher_diagonal(model, batches, loss_fn, max_batches: int = 2000,
                             log_every: int = 200):
    """Accumulate E[(d log p / d theta)^2] over proxy batches.

    Parameters
    ----------
    model : the model at theta_0; only trainable parameters are covered.
    batches : iterable of batches to score.
    loss_fn : callable(model, batch) -> scalar loss whose gradient is the score.
    max_batches : cap on how many batches contribute.
    """
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()
              if p.requires_grad}
    n_used = 0
    for i, batch in enumerate(batches):
        if i >= max_batches:
            break
        model.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch)
        if loss is None or not torch.isfinite(loss):
            continue
        loss.backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                fisher[n] += p.grad.detach() ** 2
        n_used += 1
        if log_every and n_used % log_every == 0:
            print(f"  fisher: {n_used} batches", flush=True)
    if n_used == 0:
        raise RuntimeError("Fisher estimation saw no usable batch")
    for n in fisher:
        fisher[n] /= n_used
    model.zero_grad(set_to_none=True)
    return fisher, n_used


def normalise_fisher(fisher, eps: float = 1e-12):
    """Scale the diagonal to mean 1 so lambda keeps the meaning it has in L2-SP.

    Without this the EWC penalty differs from L2-SP by an arbitrary factor equal to
    the mean Fisher, and a lambda tuned for one would be meaningless for the other.
    """
    total = sum(f.sum() for f in fisher.values())
    count = sum(f.numel() for f in fisher.values())
    mean = (total / max(count, 1)).clamp(min=eps)
    return {n: f / mean for n, f in fisher.items()}
