# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms that know the ground under the robot (Rough task only; the flat task never imports this).

Every term here equals its flat-ground original on a flat tile. Off a flat tile the posture terms follow the fitted ground plane
and relax, and two new foot terms (stumble, edge) apply. Maths: ``terrain_relative.py``; tables: ``terrain_reference.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

from . import diagnostics, foot_pose
from . import terrain_reference as tref
from . import terrain_relative as tr
from .height_command import adaptive_height_target

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

FOOT_CLEARANCE_RADIUS_M = 0.07
"""A foot must clear the highest ground within this distance, so it lifts before a step rather than while touching it."""


def _plane(env, asset: Articulation):
    ref = tref.get(env)
    quat = asset.data.root_quat_w
    yaw = math_utils.euler_xyz_from_quat(quat)[2]
    z0, sx, sy, flat = ref.plane(env, asset.data.root_pos_w[:, :2], yaw)
    return z0, sx, sy, flat


def _relax(flat: torch.Tensor, off_flat: float) -> torch.Tensor:
    """1 on a flat tile, ``off_flat`` elsewhere."""
    return torch.where(flat, torch.ones_like(flat, dtype=torch.float), torch.full_like(flat, off_flat, dtype=torch.float))


def foot_height_above_ground(env: ManagerBasedRLEnv, asset: Articulation, feet_ids: list[int]) -> torch.Tensor:
    """Foot-centre height above the highest standable ground within ``FOOT_CLEARANCE_RADIUS_M`` (N, n_feet)."""
    ref = tref.get(env)
    pos = foot_pose.body_com_pos_w(asset, feet_ids)
    ground = tr.local_max_height(ref.surface, ref.origin, tref.RES, pos[..., :2], FOOT_CLEARANCE_RADIUS_M)
    return pos[..., 2] - ground


def base_height_ground(
    env: ManagerBasedRLEnv,
    command_name: str,
    target_height: float | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    pitch_sensitivity: float = 0.25,
    lean_sensitivity: float = 0.08,
    max_penalty: float = 2.0,
    off_flat_scale: float = 0.3,
) -> torch.Tensor:
    """``base_height_l1_pitch`` measured from the fitted ground plane, scaled by ``off_flat_scale`` off flat tiles."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    target = adaptive_height_target(cmd, pitch_sensitivity, lean_sensitivity, fallback_height=target_height)
    z0, sx, sy, flat = _plane(env, asset)
    height = tr.height_above_plane(asset.data.root_pos_w[:, 2], z0, sx, sy)
    penalty = torch.clamp((height - target).abs(), max=max_penalty) * _relax(flat, off_flat_scale)
    diagnostics.log_step(env, "reward.base_height_ground", penalty)
    return penalty


def _track_angle(env, std, command_name, column, asset_cfg, slope_follow, off_flat_std_scale, use_pitch):
    asset: Articulation = env.scene[asset_cfg.name]
    z0, sx, sy, flat = _plane(env, asset)
    roll, pitch, _ = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    g_pitch, g_roll = tr.ground_pitch_roll(sx, sy)
    ground, current = (g_pitch, pitch) if use_pitch else (g_roll, roll)
    target = env.command_manager.get_command(command_name)[:, column] + slope_follow * ground
    wide = torch.where(flat, torch.ones_like(sx), torch.full_like(sx, off_flat_std_scale))
    return torch.exp(-torch.square(target - current) / (std * wide) ** 2)


def track_pitch_ground(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    slope_follow: float = 1.0, off_flat_std_scale: float = 2.0,
) -> torch.Tensor:
    """``track_pitch_exp`` with the target = command + ground pitch, and a wider kernel off flat tiles."""
    reward = _track_angle(env, std, command_name, 3, asset_cfg, slope_follow, off_flat_std_scale, True)
    diagnostics.log_step(env, "reward.track_pitch_ground", reward)
    return reward


def track_lean_ground(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    slope_follow: float = 1.0, off_flat_std_scale: float = 2.0,
) -> torch.Tensor:
    """``track_lean_exp`` with the target = command + ground roll, and a wider kernel off flat tiles."""
    reward = _track_angle(env, std, command_name, 4, asset_cfg, slope_follow, off_flat_std_scale, False)
    diagnostics.log_step(env, "reward.track_lean_ground", reward)
    return reward


def lin_vel_z_ground(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), off_flat_scale: float = 0.5
) -> torch.Tensor:
    """Stock ``lin_vel_z_l2`` scaled by ``off_flat_scale`` off flat tiles (Extreme Parkour halves it too)."""
    asset: Articulation = env.scene[asset_cfg.name]
    flat = tref.get(env).on_flat(asset.data.root_pos_w[:, :2])
    return torch.square(asset.data.root_lin_vel_b[:, 2]) * _relax(flat, off_flat_scale)


def foot_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, ratio: float = 4.0, min_side_n: float = 5.0) -> torch.Tensor:
    """1 when any foot was pushed sideways more than ``ratio`` x its vertical force in any stored physics step (see
    ``terrain_relative.stumble``). ``sensor_cfg.body_names`` are the feet; needs the sensor's force history."""
    sensor = env.scene.sensors[sensor_cfg.name]
    hist = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    value = tr.stumble(hist, ratio, min_side_n)
    diagnostics.log_step(env, "reward.foot_stumble", value)
    return value


def foot_edge(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, min_level: int = 4,
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """Number of feet standing on a 5 cm edge strip (step lip, kerb, gap rim), from terrain level ``min_level`` up."""
    asset: Articulation = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    ref = tref.get(env)
    pos = foot_pose.body_com_pos_w(asset, asset_cfg.body_ids)[..., :2]
    on_edge = tr.lookup_height(ref.edge.float(), ref.origin, tref.RES, pos) > 0.5
    force = torch.linalg.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1)
    level = env.scene.terrain.terrain_levels
    value = tr.edge_contact_count(on_edge, force > contact_threshold, level, min_level)
    diagnostics.log_step(env, "reward.foot_edge", value)
    return value
