"""Re-export shim: A-GEM episodic memory and gradient projection.

The implementation lives in `baselines/agem.py` at the root of the RPR repository,
where all of the Table 3 objectives are kept together and can be read without the
fork.  This module exists so that the fork keeps importing it by its own path,
`boltz.model.loss.agem`, exactly as upstream Boltz-2 would.

If you vendor `boltz2_rpr/` on its own, copy `baselines/` next to it, or put the RPR
repository root on PYTHONPATH.
"""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from baselines.agem import AGEMMemory, GroupAGEMMemory, project  # noqa: F401
except ModuleNotFoundError as exc:  # pragma: no cover - configuration error
    raise ModuleNotFoundError(
        "cannot import baselines.agem: expected the RPR repository root at "
        f"{_REPO_ROOT}, holding baselines/agem.py. Put the repository root on "
        "PYTHONPATH if you have moved boltz2_rpr/ elsewhere."
    ) from exc

__all__ = ["AGEMMemory", "GroupAGEMMemory", "project"]
