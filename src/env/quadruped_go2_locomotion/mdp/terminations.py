# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom termination terms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

from . import diagnostics, foot_pose, termination_math
from . import terrain_reference as tref
from . import terrain_rewards

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def invalid_state(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Terminate envs whose root or joint state has gone non-finite (NaN/Inf).

    Safety net for physics-solver edge cases upstream of anything else in the MDP (e.g. a contact-solver
    excursion), independent of whatever specific reward/observation bug they might otherwise crash PPO
    through. Logs which field and env triggered it (mdp/diagnostics.py) so a recurrence is pinpointable.
    """
    asset: Articulation = env.scene[asset_cfg.name]

    fields = {
        "invalid_state.root_pos_w": asset.data.root_pos_w,
        "invalid_state.root_quat_w": asset.data.root_quat_w,
        "invalid_state.joint_pos": asset.data.joint_pos,
        "invalid_state.joint_vel": asset.data.joint_vel,
    }

    done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name, value in fields.items():
        diagnostics.log_step(env, name, value)
        done |= ~torch.isfinite(value).reshape(value.shape[0], -1).all(dim=1)
    return done


def foot_stuck(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    depth_below_m: float = 0.05,
    max_foot_speed: float = 0.1,
    min_command: float = 0.1,
    grace_steps: int = 50,
    terminate: bool = True,
) -> torch.Tensor:
    """End the episode when a foot stays wedged below the ground (a gap) for ``grace_steps`` control steps in a row.

    A foot is wedged when it is more than ``depth_below_m`` under the highest ground around it, moves slower than
    ``max_foot_speed`` m/s, stands on a gaps tile, and a walk of at least ``min_command`` m/s is commanded (a robot told to stand may stand with a
    foot in a hole). ``grace_steps`` (50 = 1 s at 50 Hz) is the time the policy gets to free the leg itself. The stuck
    fraction and mean counter are logged either way; with ``terminate=False`` this term only measures how often it happens
    (the A/B baseline). Rough terrain only: without the terrain reference nothing is ever stuck.
    """
    done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if getattr(env.scene.terrain.cfg, "terrain_generator", None) is None:  # flat plane: no gaps, no terrain reference
        return done
    asset: Articulation = env.scene[asset_cfg.name]
    height = terrain_rewards.foot_height_above_ground(env, asset, asset_cfg.body_ids)
    vel_xy = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    command_xy = env.command_manager.get_command(command_name)[:, :2]
    foot_xy = foot_pose.body_com_pos_w(asset, asset_cfg.body_ids)[..., :2]
    on_gap = tref.get(env).on_gap(foot_xy)
    stuck = termination_math.foot_stuck_mask(height, vel_xy, command_xy, depth_below_m, max_foot_speed, min_command, on_gap)
    diagnostics.log_step(env, "termination.foot_in_gap_fraction", ((height < -depth_below_m) & on_gap).any(dim=1).float())
    counter = getattr(env, "_foot_stuck_steps", None)
    if counter is None:
        counter = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    counter = env._foot_stuck_steps = termination_math.update_stuck_counter(counter, stuck)
    diagnostics.log_step(env, "termination.foot_stuck_fraction", stuck.float())
    diagnostics.log_step(env, "termination.foot_stuck_steps", counter.float())
    return counter >= grace_steps if terminate else done


def toppled(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    tilt_cos: float = -0.5,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """End the episode when a thigh touches something while the base is tilted past ~60 degrees (``tilt_cos`` = -cos 60).

    A thigh on the ground with the body upright is a graze (stepping on a block) and is only penalised by the reward;
    with the body on its side it is a real topple. ``tilt_cos`` 1.0 or more makes this a pure contact trigger.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    history = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids]
    return termination_math.toppled_mask(history, asset.data.projected_gravity_b[:, 2], tilt_cos, force_threshold)
