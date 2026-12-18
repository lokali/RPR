"""Continual-learning baselines and the RPR objective, as used in Table 3.

Every algorithm here is our own implementation (see README.md in this directory).
They are plain modules with no Boltz-specific imports beyond torch, so they can be
read -- and reused -- without the fork.

The fork reaches them through thin re-export shims at
boltz2_rpr/src/boltz/model/loss/<name>.py, so that `boltz` keeps importing them by
its own module path while the implementations live in one readable place.
"""
