# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ground-relative maths for the rough terrain, free of Isaac Lab imports (tests load this file by path).

The terrain is sampled once into a height map ``hmap[i, j]`` (``i`` along world x, ``j`` along y; cell ``(i, j)`` covers
``origin + (i, j) * res`` to ``+ res``). Rewards then look heights up in that table instead of ray-casting every step.

Conventions match Isaac Lab's ``euler_xyz_from_quat``: a positive pitch is nose DOWN, so ground rising ahead of the robot
has a NEGATIVE ground pitch; a positive roll lifts the robot's left side, so ground rising to the left has a positive roll.
"""

from __future__ import annotations


import torch

MAX_TILT = 0.4
"""Largest ground tilt (rad) the reference follows; a 0.30 slope is 0.29 rad, a step face is far above this."""

HEIGHTMAP_SHAPE = (1.6, 1.0, 17, 11)
"""Critic heightmap window: length ahead (m), width across (m), points ahead, points across (0.1 m apart, 187 in all)."""
HEIGHTMAP_SCALE = 5.0
HEIGHTMAP_CLIP_M = 1.0
CLEARANCE_CLIP_M = 0.5
STANCE_HEIGHT_M = 0.337
FOOT_RADIUS_M = 0.022

EDGE_JUMP_M = 0.025
"""Height difference between neighbouring 5 cm cells above which the pair is a sharp edge (a 0.30 slope gives 0.015)."""


def patch_offsets(length: float, width: float, nx: int, ny: int) -> torch.Tensor:
    """Sample points (nx*ny, 2) of a patch centred on the robot, in its (forward, left) frame."""
    fx = torch.linspace(-length / 2, length / 2, nx)
    fy = torch.linspace(-width / 2, width / 2, ny)
    gx, gy = torch.meshgrid(fx, fy, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)


def rotate_offsets(offsets: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Turn (P, 2) body-frame offsets by each env's yaw: (N, P, 2) world-frame offsets."""
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    fx, fy = offsets[None, :, 0], offsets[None, :, 1]
    return torch.stack([c * fx - s * fy, s * fx + c * fy], dim=-1)


def _cells(origin: torch.Tensor, res: float, xy: torch.Tensor, shape) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = torch.floor((xy - origin) / res).long()
    i, j = idx[..., 0], idx[..., 1]
    inside = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    return i.clamp(0, shape[0] - 1), j.clamp(0, shape[1] - 1), inside


def lookup_height(hmap: torch.Tensor, origin: torch.Tensor, res: float, xy: torch.Tensor) -> torch.Tensor:
    """Height of the cell under each world point ``xy`` (..., 2); 0 outside the map."""
    i, j, inside = _cells(origin, res, xy, hmap.shape)
    return torch.where(inside, hmap[i, j], torch.zeros((), dtype=hmap.dtype, device=hmap.device))


def local_max_height(hmap: torch.Tensor, origin: torch.Tensor, res: float, xy: torch.Tensor, radius: float) -> torch.Tensor:
    """Highest cell among the point and four points ``radius`` away on the axes: what a foot must clear. ``xy``: (..., 2)."""
    d = torch.tensor([[0.0, 0.0], [radius, 0.0], [-radius, 0.0], [0.0, radius], [0.0, -radius]], device=xy.device)
    z = lookup_height(hmap, origin, res, xy[..., None, :] + d)
    return z.max(dim=-1).values


def fit_plane(offsets: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Least-squares plane through heights ``z`` (N, P) sampled at the body-frame ``offsets`` (P, 2) of a symmetric grid.

    Returns the plane height at the robot (N,), and its slopes ahead and to the left (rise over run).
    """
    z0 = z.mean(dim=1)
    dz = z - z0[:, None]
    x, y = offsets[:, 0], offsets[:, 1]
    sx = (dz * x).sum(dim=1) / (x * x).sum()
    sy = (dz * y).sum(dim=1) / (y * y).sum()
    return z0, sx, sy


def ground_pitch_roll(slope_fwd: torch.Tensor, slope_left: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pitch and roll (rad, Isaac convention) a body lying on the plane has, each clamped to +-``MAX_TILT``."""
    pitch = (-torch.atan(slope_fwd)).clamp(-MAX_TILT, MAX_TILT)
    roll = torch.atan(slope_left).clamp(-MAX_TILT, MAX_TILT)
    return pitch, roll


def height_above_plane(
    base_z: torch.Tensor, plane_z: torch.Tensor, slope_fwd: torch.Tensor, slope_left: torch.Tensor
) -> torch.Tensor:
    """Distance from the base to the plane measured along the plane's normal (equals ``base_z - plane_z`` on flat ground)."""
    tilt = torch.atan(torch.hypot(slope_fwd, slope_left)).clamp(max=MAX_TILT)
    return (base_z - plane_z) * torch.cos(tilt)


def fill_gaps(ground: torch.Tensor, gap_cells: torch.Tensor) -> torch.Tensor:
    """Surface a foot can stand on: on gap tiles the pits count as ground level (0), so hovering over one earns nothing."""
    return torch.where(gap_cells, ground.clamp(min=0.0), ground)


def edge_map(ground: torch.Tensor, allowed: torch.Tensor, res: float) -> torch.Tensor:
    """Cells within one cell (5 cm) of a sharp height jump, only where ``allowed`` (steps, kerbs, gaps; not bumpy ground)."""
    del res
    jump = torch.zeros_like(ground, dtype=torch.bool)
    dx = (ground[1:, :] - ground[:-1, :]).abs() > EDGE_JUMP_M
    dy = (ground[:, 1:] - ground[:, :-1]).abs() > EDGE_JUMP_M
    jump[1:, :] |= dx
    jump[:-1, :] |= dx
    jump[:, 1:] |= dy
    jump[:, :-1] |= dy
    grown = jump.clone()
    grown[1:, :] |= jump[:-1, :]
    grown[:-1, :] |= jump[1:, :]
    grown[:, 1:] |= jump[:, :-1]
    grown[:, :-1] |= jump[:, 1:]
    return grown & allowed


def heightmap_values(
    ground_z: torch.Tensor, base_z: torch.Tensor, stance_height: float = STANCE_HEIGHT_M,
    scale: float = HEIGHTMAP_SCALE, clip_m: float = HEIGHTMAP_CLIP_M,
) -> torch.Tensor:
    """Critic heightmap values (N, P): ground height at each point relative to where a normally standing robot has it.

    ``ground_z`` (N, P) is the ground height at the window points and ``base_z`` (N,) the base height. 0 means the ground is
    where a stance-height robot expects it, positive is higher ground (a 10 cm step reads 0.5), clipped to +-``clip_m`` and
    multiplied by ``scale`` so the values are the size of the other critic inputs (no observation normaliser is active).
    """
    return ((ground_z + stance_height - base_z[:, None]).clamp(-clip_m, clip_m)) * scale


def foot_clearance_values(
    foot_height: torch.Tensor, radius: float = FOOT_RADIUS_M, clip_m: float = CLEARANCE_CLIP_M, scale: float = HEIGHTMAP_SCALE
) -> torch.Tensor:
    """Critic foot clearance (N, F): sole height above the nearby ground (centre height minus the foot radius), clipped and scaled."""
    return (foot_height - radius).clamp(-clip_m, clip_m) * scale


def edge_contact_count(
    on_edge: torch.Tensor, in_contact: torch.Tensor, level: torch.Tensor, min_level: int
) -> torch.Tensor:
    """Number of feet touching an edge cell, counted only from terrain ``level`` ``min_level`` up. Inputs (N, F) / (N,)."""
    count = (on_edge & in_contact).float().sum(dim=1)
    return torch.where(level >= min_level, count, torch.zeros_like(count))


def stumble(force_history: torch.Tensor, ratio: float = 4.0, min_side_n: float = 5.0) -> torch.Tensor:
    """1 where any foot was pushed sideways harder than ``ratio`` x its vertical force in any stored physics step, else 0.

    ``force_history`` is the contact sensor's (N, T, F, 3) normal-force history. Flat ground pushes straight up, a 0.30 slope
    gives a sideways/vertical ratio of 0.3, a vertical step face gives a very large one. ``min_side_n`` ignores grazes.
    """
    side = torch.linalg.norm(force_history[..., :2], dim=-1)
    up = force_history[..., 2].abs()
    hit = (side > ratio * up) & (side > min_side_n)
    return hit.flatten(1).any(dim=1).float()


__all__ = [n for n in dir() if not n.startswith("_") and n not in ("annotations", "math", "torch")]
