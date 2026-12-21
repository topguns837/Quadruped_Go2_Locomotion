# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Foot centre-of-mass positions without Isaac Lab's per-step `get_coms` call.

`asset.data.body_com_pose_w` rebuilds every body's COM pose each step, and to do so reads all COM offsets from PhysX
(`get_coms`, a CPU round trip, ~11 ms at 2048 robots). The foot COM offsets never change: the only COM randomisation
is on the base (`events.randomize_base_com_curriculum`). So the offsets of the requested bodies are read once per
asset and the world position is `link_pos + rotate(link_quat, offset)`, using the link poses PhysX already provides
each step. If a future event moves a foot COM, call `forget(asset)` after it. Torch only, no Isaac Lab import.
"""

from __future__ import annotations

import torch

_ATTR = "_go2_cached_com_offsets"


def _rotate(quat_wxyz: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate `vec` by unit quaternions (w, x, y, z); same result as isaaclab.utils.math.quat_apply."""
    w, xyz = quat_wxyz[..., :1], quat_wxyz[..., 1:]
    t = 2.0 * torch.cross(xyz, vec, dim=-1)
    return vec + w * t + torch.cross(xyz, t, dim=-1)


def forget(asset) -> None:
    """Drop the cached offsets (needed only if something moves a COM of a body used here)."""
    if hasattr(asset, _ATTR):
        delattr(asset, _ATTR)


def com_offsets_b(asset, body_ids: list[int]) -> torch.Tensor:
    """COM position of `body_ids` in their link frames, (num_envs, n, 3); read from PhysX once per asset."""
    cache = getattr(asset, _ATTR, None)
    if cache is None:
        cache = {}
        setattr(asset, _ATTR, cache)
    key = tuple(body_ids)
    if key not in cache:
        cache[key] = asset.data.body_com_pos_b[:, list(body_ids)].clone()
    return cache[key]


def body_com_pos_w(asset, body_ids: list[int]) -> torch.Tensor:
    """World position of the COM of `body_ids`, (num_envs, n, 3); equal to `body_com_pose_w[:, body_ids, :3]`."""
    ids = list(body_ids)
    data = asset.data
    return data.body_link_pos_w[:, ids] + _rotate(data.body_link_quat_w[:, ids], com_offsets_b(asset, ids))
