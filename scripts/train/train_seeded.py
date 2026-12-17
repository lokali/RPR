"""Explicitly seeded entry point for the Boltz-2 affinity trainer.

Every arm of the paper's main table was launched through this wrapper, so that the
training seed is fixed before Lightning, the dataloaders or the featuriser touch any
random state.  The underlying training code and configs are unchanged.

Usage (normally via scripts/train/train.sh):

    TRAIN_SEED=2027 python scripts/train/train_seeded.py <trainv2 args ...>

The wrapper locates trainv2.py inside the bundled fork (boltz2_rpr/) relative to this
file, so the repository can live anywhere.
"""

import os
import runpy
import sys
from pathlib import Path

import numpy as np
import pytorch_lightning as pl

seed = int(os.environ["TRAIN_SEED"])
pl.seed_everything(seed, workers=True)

# Training featurisation calls np.random.default_rng() without a seed.  Derive its
# seed from the globally/worker-seeded NumPy stream so that runs are reproducible;
# explicitly seeded validation streams are left intact.
original_default_rng = np.random.default_rng


def seeded_default_rng(seed=None):
    if seed is None:
        seed = int(np.random.randint(0, 2**32, dtype=np.uint32))
    return original_default_rng(seed)


np.random.default_rng = seeded_default_rng

repo_root = Path(__file__).resolve().parents[2]
entry = repo_root / "boltz2_rpr" / "scripts" / "train" / "trainv2.py"
if not entry.exists():  # allow an external fork checkout
    entry = Path(os.environ.get("RPR_TRAINV2", entry))
if not entry.exists():
    raise SystemExit(f"trainv2.py not found at {entry}; set RPR_TRAINV2 to its path")

sys.path.insert(0, str(entry.parent))
sys.argv[0] = str(entry)
print(
    f"[seed-audit] training_seed={seed}; workers=True; implicit default_rng seeded; "
    "validation seed unchanged",
    flush=True,
)
runpy.run_path(str(entry), run_name="__main__")
