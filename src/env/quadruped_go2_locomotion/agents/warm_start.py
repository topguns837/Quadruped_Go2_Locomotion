# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Start a perceptive policy from a trained blind one (Train C from iter4), exactly.

A parent checkpoint (iter4: a plain ``ActorCritic``, 47 actor inputs, 50 critic inputs, MLPs 256-512-128) is copied into a child whose
layers are the same except that the FIRST layer of the actor MLP also reads the GRU output and the first layer of the critic MLP also
reads the terrain. Those first layers get the parent's columns on the left and ZERO on the right, so at iteration 0 the child computes
exactly the parent's function (the new inputs are multiplied by zero) and learns to use the picture and the terrain from there.

``widen_state_dict`` is the pure rule; ``apply_warm_start`` applies it to a policy. No simulator needed.
"""

from __future__ import annotations

import torch


def widen_state_dict(target: dict[str, torch.Tensor], source: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict]:
    """The target entries to overwrite, built from ``source``: ``(updates, report)``.

    Every source key must exist in the target. Equal shapes are copied; a 2-D weight with the same number of rows and MORE columns in
    the target keeps the source's columns on the left and gets zeros on the right. Anything else is an error, so a wrong parent fails
    loudly instead of being half-copied. Target keys that the source does not have (the perceptive parts) are not touched.
    """
    updates: dict[str, torch.Tensor] = {}
    zero_columns: dict[str, int] = {}
    for key, value in source.items():
        if key not in target:
            raise ValueError(f"warm start: parent key {key!r} has no counterpart in the new network")
        want = target[key]
        if want.shape == value.shape:
            updates[key] = value.detach().clone().to(want.dtype)
        elif value.dim() == 2 and want.dim() == 2 and want.shape[0] == value.shape[0] and want.shape[1] > value.shape[1]:
            widened = torch.zeros_like(want)
            widened[:, : value.shape[1]] = value.to(want.dtype)
            updates[key] = widened
            zero_columns[key] = int(want.shape[1] - value.shape[1])
        else:
            raise ValueError(f"warm start: {key!r} cannot be widened from {tuple(value.shape)} to {tuple(want.shape)}")
    return updates, {"copied": sorted(updates), "zero_columns": zero_columns}


def apply_warm_start(policy: torch.nn.Module, source_state: dict[str, torch.Tensor]) -> dict:
    """Copy ``source_state`` (a checkpoint's ``model_state_dict``) into ``policy`` with :func:`widen_state_dict`; returns the report."""
    state = policy.state_dict()
    updates, report = widen_state_dict(state, source_state)
    state.update(updates)
    policy.load_state_dict(state, strict=True)
    return report
