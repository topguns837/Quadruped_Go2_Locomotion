# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Torch-only maths of the stuck-foot and topple terminations (no Isaac Lab import, so it is unit-testable on its own).

``terminations.py`` reads the simulator state and calls these; the thresholds are explained there.
"""

from __future__ import annotations

import torch


def foot_stuck_mask(
    foot_height: torch.Tensor,
    foot_vel_xy: torch.Tensor,
    command_xy: torch.Tensor,
    depth_below_m: float,
    max_foot_speed: float,
    min_command: float,
    on_gap: torch.Tensor | None = None,
) -> torch.Tensor:
    """(N,) True where a foot sits ``depth_below_m`` below the surrounding ground, is nearly still, and a walk is commanded.

    Args:
        foot_height: foot height above the highest ground near it, (N, n_feet).
        foot_vel_xy: foot horizontal world velocity, (N, n_feet, 2).
        command_xy: commanded horizontal base velocity, (N, 2).
        on_gap: (N, n_feet) True for feet standing on a gaps tile; with it, only those feet count (a foot at the base of a step
            riser also reads "below the ground around it" but is not stuck in a gap).
    """
    wedged = (foot_height < -depth_below_m) & (torch.linalg.norm(foot_vel_xy, dim=-1) < max_foot_speed)
    if on_gap is not None:
        wedged = wedged & on_gap
    commanded = torch.linalg.norm(command_xy, dim=-1) >= min_command
    return wedged.any(dim=1) & commanded


def update_stuck_counter(counter: torch.Tensor, stuck: torch.Tensor) -> torch.Tensor:
    """Consecutive stuck steps: +1 where ``stuck``, back to 0 elsewhere (also when a reset re-spawns the env)."""
    return torch.where(stuck, counter + 1, torch.zeros_like(counter))


def toppled_mask(
    thigh_force_history: torch.Tensor, projected_gravity_z: torch.Tensor, tilt_cos: float, force_threshold: float
) -> torch.Tensor:
    """(N,) True when a thigh link touches something AND the base is tilted past the limit.

    ``thigh_force_history`` is (N, history, n_thighs, 3); ``projected_gravity_z`` is -1 upright and rises toward 0 (sideways)
    and +1 (upside down), so tilted past angle t means ``projected_gravity_z > -cos(t)`` (``tilt_cos`` = -cos t). The tilt gate
    is what lets a thigh graze a block while climbing without ending the episode.
    """
    touching = (torch.linalg.norm(thigh_force_history, dim=-1).amax(dim=1) > force_threshold).any(dim=1)
    return touching & (projected_gravity_z > tilt_cos)
