# What we changed in the Boltz-2 fork

`rpr_over_upstream.diff` is the complete difference between

* **upstream**: [molecularinformatics/Boltz2_affinity](https://github.com/molecularinformatics/Boltz2_affinity)
  at commit `bc06a0b` ("instruction on how to run affinity fine-tuning"), itself a fork
  of [jwohlwend/boltz](https://github.com/jwohlwend/boltz), and
* **ours**: the `boltz2_rpr/` tree in this repository.

It is published for review, not as a build step: `boltz2_rpr/` already contains the
result. To inspect the method's integration into the training step, read
`boltz2_rpr/src/boltz/model/models/boltz2.py` together with
`src/boltz/model/loss/group_dro.py`, or read the diff.

To reproduce it against a fresh upstream checkout:

```bash
git clone https://github.com/molecularinformatics/Boltz2_affinity upstream
git -C upstream checkout bc06a0b
diff -ruN --exclude=__pycache__ --exclude='*.pyc' upstream rel/boltz2_rpr
```

The paths in the diff are `upstream/...` against `rel/boltz2_rpr/...`, so applying it
with `patch -p1` requires renaming your checkout accordingly; reading it is the intended
use. `THIRD_PARTY_NOTICES.md` lists the changed and added files with what each does.

Two hunks in `src/boltz/data/parse/schema.py` are **bug fixes against upstream
behaviour**, not part of the method: base-36 atom-name indices, and priming the RDKit
property cache before the fragment chooser. Anyone fine-tuning Boltz-2 on ligands above
roughly 100 atoms needs both, independently of this paper — see `docs/DATA.md`.
