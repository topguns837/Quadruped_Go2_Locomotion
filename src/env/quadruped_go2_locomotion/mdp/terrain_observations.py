# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Critic-only terrain observations of the Rough task: a heightmap around the robot, foot contacts and foot clearances.

The critic is discarded after training, so it may see exact simulator values the real robot cannot measure. The actor never reads
these (they sit in their own ``terrain`` observation group). Maths: ``terrain_relative.py``; ground table: ``terrain_reference.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

from . import terrain_reference as tref
from . import terrain_relative as tr
from .terrain_rewards import foot_height_above_ground

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_MARKER_LEVEL_BAND = 0.25  # scaled units, 5 cm of height
_MARKER_RADIUS_M = 0.03  # a 6 cm ball: the old 1.5 cm radius was a speck from the follow camera
_MARKER_LIFT_M = 0.04  # centre above the ground, so the ball sits on the surface


def _show_heightmap(env, ground: torch.Tensor, values: torch.Tensor, pts: torch.Tensor, marker_envs: int = 1) -> None:
    """Draw the heightmap points of the first ``marker_envs`` robots on the ground: blue = lower than stance, green = level,
    red = higher."""
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
    import isaaclab.sim as sim_utils

    markers = getattr(env, "_heightmap_markers", None)
    if markers is None:
        def ball(color):
            return sim_utils.SphereCfg(radius=_MARKER_RADIUS_M, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))

        cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/terrain_heightmap",
            markers={"lower": ball((0.1, 0.2, 1.0)), "level": ball((0.1, 0.8, 0.2)), "higher": ball((1.0, 0.2, 0.1))},
        )
        markers = env._heightmap_markers = VisualizationMarkers(cfg)
    n = max(1, min(int(marker_envs), values.shape[0]))
    v = values[:n].reshape(-1)
    index = torch.where(v > _MARKER_LEVEL_BAND, 2, torch.where(v < -_MARKER_LEVEL_BAND, 0, 1))
    xy = pts[:n].reshape(-1, 2)
    xyz = torch.cat([xy, ground[:n].reshape(-1, 1) + _MARKER_LIFT_M], dim=-1)
    markers.visualize(translations=xyz, marker_indices=index)


def terrain_heightmap(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    show_markers: bool = False,
    marker_envs: int = 1,
) -> torch.Tensor:
    """(N, 187) ground heights in a 1.6 x 1.0 m window under the base, turned with the robot's yaw only (pitch and roll are
    ignored), relative to a stance-height robot, clipped and scaled (``terrain_relative.heightmap_values``). Uses the true
    ground, so gaps are holes."""
    asset: Articulation = env.scene[asset_cfg.name]
    ref = tref.get(env)
    yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)[2]
    pts = tr.rotate_offsets(ref.hm_offsets, yaw) + asset.data.root_pos_w[:, None, :2]
    ground = tr.lookup_height(ref.ground, ref.origin, tref.RES, pts)
    values = tr.heightmap_values(ground, asset.data.root_pos_w[:, 2])
    if show_markers:  # play only: ``env.observations.terrain.heightmap.params.show_markers=True``
        _show_heightmap(env, ground, values, pts, marker_envs)
    return values


def foot_contacts(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    """(N, 4) 1.0 for each foot pressing on something with more than ``threshold`` N, else 0.0."""
    sensor = env.scene.sensors[sensor_cfg.name]
    force = torch.linalg.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1)
    return (force > threshold).float()


def foot_clearances(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """(N, 4) sole height above the highest ground within 7 cm of each foot, clipped and scaled."""
    asset: Articulation = env.scene[asset_cfg.name]
    return tr.foot_clearance_values(foot_height_above_ground(env, asset, asset_cfg.body_ids))
