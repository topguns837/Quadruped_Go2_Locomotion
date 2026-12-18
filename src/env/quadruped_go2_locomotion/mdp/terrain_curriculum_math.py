# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain-level curriculum and command-limit maths, free of Isaac Lab imports (tests load this file by path)."""

from __future__ import annotations

import torch

UP_FRACTION = 0.8
DOWN_FRACTION = 0.5
MIN_COMMANDED_M = 2.0


def progress_step(cmd_xy: torch.Tensor, vel_xy: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """One control step of progress: (commanded distance, distance covered along the command), each (N,).

    Both vectors are in the robot's body frame. A robot that goes the other way covers negative distance.
    """
    speed = torch.linalg.norm(cmd_xy, dim=-1)
    direction = cmd_xy / speed.clamp(min=1e-6)[:, None]
    along = (vel_xy * direction).sum(dim=-1) * dt
    return speed * dt, torch.where(speed > 1e-6, along, torch.zeros_like(along))


def level_move(
    survived: torch.Tensor, commanded_m: torch.Tensor, covered_m: torch.Tensor,
    up: float = UP_FRACTION, down: float = DOWN_FRACTION, min_commanded_m: float = MIN_COMMANDED_M,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(move_up, move_down) booleans per env for the terrain level.

    Up: survived and covered at least ``up`` of the commanded distance. Down: fell, or covered under ``down`` of it.
    Unchanged: survived with under ``min_commanded_m`` commanded (standing, so there is nothing to judge).
    """
    enough = commanded_m >= min_commanded_m
    frac = covered_m / commanded_m.clamp(min=1e-6)
    move_up = survived & enough & (frac >= up)
    move_down = ~survived | (survived & enough & (frac < down))
    return move_up, move_down


def limit_command(
    cmd: torch.Tensor, off_flat: torch.Tensor, max_back: float = 0.3, max_side: float = 0.3, angle_scale: float = 0.3
) -> torch.Tensor:
    """Command (N, >=5) as applied: off flat tiles backward and sideways speed are capped and pitch/lean scaled.

    Returns a new tensor; forward speed, yaw rate and height are untouched, and flat tiles are untouched.
    """
    out = cmd.clone()
    out[:, 0] = torch.where(off_flat, cmd[:, 0].clamp(min=-max_back), cmd[:, 0])
    out[:, 1] = torch.where(off_flat, cmd[:, 1].clamp(-max_side, max_side), cmd[:, 1])
    scale = torch.where(off_flat, torch.full_like(cmd[:, 3], angle_scale), torch.ones_like(cmd[:, 3]))
    out[:, 3] = cmd[:, 3] * scale
    out[:, 4] = cmd[:, 4] * scale
    return out
