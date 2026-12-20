# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
@brief Custom reward and penalty terms for Go2 locomotion: tracking, posture, gait, smoothness and stand-still.

@details Each term follows the Isaac Lab MDP pattern, returns a (num_envs,) tensor, and is registered with
its weight in RewardsCfg (env_cfg.py). Most terms also log their value to step_diagnostics.log.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.envs.mdp import rewards as _stock
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

from . import diagnostics, gait_math
from .height_command import adaptive_height_target

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """
    @brief Penalize joint position deviation from a target value.

    @param env The environment.
    @param target Target joint angle (rad).
    @param asset_cfg Robot and joints to check.
    @return Sum of squared deviations per env.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)


def track_pitch_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """
    @brief Reward tracking of target pitch (lean) angle using exponential kernel.

    @details The target pitch angle is commanded by the 4th component of the command buffer
    (index 3). Positive values lean forward, negative values lean backward.

    @param env The environment.
    @param std Kernel width (rad); a smaller value demands tighter tracking.
    @param command_name Command term to read (base_velocity).
    @param asset_cfg The robot to read.
    @return exp(-(pitch error)^2 / std^2) per env, in (0, 1].
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # Get target pitch from command (4th component, index 3)
    target_pitch = env.command_manager.get_command(command_name)[:, 3]
    # Extract current pitch angle from quaternion
    import isaaclab.utils.math as math_utils
    current_lean, current_pitch, _ = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    # compute the exponential reward
    pitch_error = torch.square(target_pitch - current_pitch)
    reward = torch.exp(-pitch_error / std**2)
    diagnostics.log_step(env, "reward.track_pitch_exp", reward)
    return reward


def track_lean_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """
    @brief Reward tracking of target lean angle using exponential kernel.

    @details The target lean angle is commanded by the 5th component of the command buffer
    (index 4). Positive values lean right, negative values lean left.

    @param env The environment.
    @param std Kernel width (rad); a smaller value demands tighter tracking.
    @param command_name Command term to read (base_velocity).
    @param asset_cfg The robot to read.
    @return exp(-(lean error)^2 / std^2) per env, in (0, 1].
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # Get target lean from command (5th component, index 4)
    target_lean = env.command_manager.get_command(command_name)[:, 4]
    # Extract current lean angle from quaternion
    import isaaclab.utils.math as math_utils
    current_lean, current_pitch, _ = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    # compute the exponential reward
    lean_error = torch.square(target_lean - current_lean)
    reward = torch.exp(-lean_error / std**2)
    diagnostics.log_step(env, "reward.track_lean_exp", reward)
    return reward


def base_height_l1_pitch(
    env: ManagerBasedRLEnv,
    command_name: str,
    target_height: float | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    pitch_sensitivity: float = 0.25,
    lean_sensitivity: float = 0.08,
    max_penalty: float = 2.0,
) -> torch.Tensor:
    """
    @brief Height penalty toward a fixed default stance height, with a small pitch/lean allowance.

    @details
    **L1 (absolute error), not L2.** A quadratic height penalty is flat near zero error -- at -4 weight a
    ~10 cm droop logged only ~0.04/s against ~+14/s of tracking rewards, so the policy knelt (front legs
    folded, base low) nearly for free, and raising the weight enough to bite at 5 cm made normal transients
    (foot-strike, pitch change) spike and destabilise. L1 has a constant gradient: a 5 cm droop always costs
    ``0.05 * |weight|``, a 10 cm droop ``0.10 * |weight|``, with no transient blow-up. See the iter-3 plan.

    The target is the COMMANDED height (command component [5], see mdp.height_command) scored against the
    simulator's ground-truth base height ``root_pos_w[:, 2]``. Actual height is never an observation -- the real
    robot cannot measure it -- so the policy only ever sees the command and must infer the achieved height from
    proprioception. `target_height` is only a fallback for a legacy 5-wide command buffer with no height
    component. The adaptive pitch/lean offset is kept: it reads the commanded pitch/lean (components [3]/[4]) so
    the robot isn't penalized for naturally sitting slightly lower/higher while pitching or leaning.

    `max_penalty` is defence in depth: `root_pos_w[:, 2]` has no physical bound (unlike `joint_pos`), so an
    unclamped absolute error can reach hundreds if a robot ever leaves the terrain and free-falls (observed:
    the world edge is at +-148 m, robots walked off it here). The primary fix is a wider terrain border plus
    the `terrain_out_of_bounds` termination; this clamp only bounds the damage. max_penalty=2.0 saturates at
    a 2 m height error, far beyond any normal operation.

    @param env The environment.
    @param command_name Name of the command to read the current pitch/lean from.
    @param target_height Fallback stance height (m), used ONLY when the command has no height component. Should match
    the default joint pose's natural standing height so this reward doesn't fight joint_deviation_l1.
    @param asset_cfg The robot to read.
    @param pitch_sensitivity How much target height increases per radian of commanded pitch. A value of 0.15 means ~15cm
    higher target per radian of pitch.
    @param lean_sensitivity How much target height increases per radian of commanded lean. A value of 0.08 means ~8cm
    higher target per radian of lean.
    @param max_penalty Upper bound on the absolute height error (m), see above.
    @return Absolute height error per env (m), at most max_penalty.
    """

    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # Commanded height plus the pitch/lean allowance (mdp.height_command; raises rather than defaulting to 0 m if
    # the command has no height and no fallback was configured)
    cmd = env.command_manager.get_command(command_name)
    adaptive_target = adaptive_height_target(cmd, pitch_sensitivity, lean_sensitivity, fallback_height=target_height)
    # L1 penalty (absolute height error) from adaptive target, clamped -- see max_penalty above
    penalty = torch.clamp(torch.abs(asset.data.root_pos_w[:, 2] - adaptive_target), max=max_penalty)
    diagnostics.log_step(env, "reward.base_height_l1_pitch", penalty)
    return penalty


def foot_sliding_exp(
    env: ManagerBasedRLEnv,
    std: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    feet_body_names: list[str] | None = None,
    contact_threshold: float = 0.5,
    foot_radius: float = 0.022,
) -> torch.Tensor:
    """
    @brief Penalize foot sliding using an exponential kernel.

    @details For each foot body in contact with the ground (contact force magnitude
    exceeds ``contact_threshold``), computes the horizontal world-frame velocity of the
    foot's contact point (sphere centre velocity corrected for rolling, radius ``foot_radius``). Returns a penalty value between 0 (no sliding) and ~1 (fast sliding).
    Non-contacted feet contribute 0 penalty (no penalty during the swing phase).

    The returned value is a **penalty** (positive = bad). It is multiplied by ``weight < 0``
    in the reward config so the total contribution is negative when sliding.

    @param env The environment.
    @param std Standard deviation for the exponential kernel. Controls how quickly the penalty grows with sliding speed.
    Use ``sqrt(0.04)`` (= 0.2) as a starting point -- a foot sliding at 0.2 m/s gives penalty ``1 - exp(-1)`` ~ 0.63.
    @param sensor_cfg Contact sensor configuration. The sensor must monitor all robot bodies so that body indices align
    between the sensor and the articulation. Commonly the same ``SceneEntityCfg`` used by ``undesired_contacts``.
    @param asset_cfg Articulation configuration for the robot. Used to access body COM velocities. Defaults to the
    "robot" asset.
    @param feet_body_names **Required**. List of rigid-body names for the foot end-effectors. These names must match the
    body names in the articulation (case-sensitive). Typical Go2 values: ``["FL_foot", "FR_foot", "RL_foot",
    "RR_foot"]``.
    @param contact_threshold Minimum contact force magnitude (N) for a body to be considered in contact with the ground.
    @param foot_radius Foot collision-sphere radius (m), 0.022 in Unitree's go2_description.
    @return Mean per-foot sliding penalty per env, in [0, 1).
    @throws ValueError feet_body_names is not given.
    @throws RuntimeError A resolved foot index is outside the articulation's bodies.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[sensor_cfg.name]

    # --- resolve feet body ids from names ---
    if feet_body_names is None:
        raise ValueError(
            "foot_sliding_exp requires 'feet_body_names'. "
            "Pass the foot rigid-body names from your USD hierarchy, e.g. "
            "[\"FL_foot\", \"FR_foot\", \"RL_foot\", \"RR_foot\"]."
        )
    feet_list, resolved_names = asset.find_bodies(feet_body_names)
    num_art_bodies = asset.data.body_com_vel_w.shape[1]

    # Validate indices are in range
    for fid in feet_list:
        if fid < 0 or fid >= num_art_bodies:
            raise RuntimeError(
                f"Resolved foot body index {fid} is out of bounds [0, {num_art_bodies}). "
                f"feet_body_names={feet_body_names}, resolved_names={resolved_names}, "
                f"asset body_names={[asset.data.body_names[i] for i in range(min(len(asset.data.body_names), 30))]}"
            )

    # --- map sensor body names → feet local sensor indices ---
    # The contact sensor and articulation have independent index spaces; match by name.
    sensor_name_to_idx = {
        name: i for i, name in enumerate(contact_sensor.body_names)
    }
    feet_sensor_local: dict[str, int] = {}  # foot name → local index in contact sensor
    for fname in resolved_names:
        if fname in sensor_name_to_idx:
            feet_sensor_local[fname] = sensor_name_to_idx[fname]

    # --- contact detection (current timestep) ---
    net_forces = contact_sensor.data.net_forces_w
    is_contact_all = torch.norm(net_forces, dim=-1) > contact_threshold  # (N, num_sensor_bodies)

    # --- contact-point velocity (world frame, horizontal) ---
    # Sliding is the velocity of the point touching the ground, not of the foot sphere's centre: in normal
    # stance the centre still moves at w x r as the leg rotates over a stationary foot. The contact point is
    # r below the centre, so v_contact = v_com + w x (-r * z_hat) = v_com - r * (w_y, -w_x, 0).
    _ = asset.data.body_com_vel_w  # trigger timestamped buffer refresh
    foot_vel_w = asset.data.body_com_vel_w[:, feet_list, :]  # (N, n_feet, 6): linear, angular
    lin_xy = foot_vel_w[:, :, 0:2]
    ang = foot_vel_w[:, :, 3:6]
    contact_vel_x = lin_xy[..., 0] - foot_radius * ang[..., 1]
    contact_vel_y = lin_xy[..., 1] + foot_radius * ang[..., 0]
    sliding_speed = torch.sqrt(contact_vel_x**2 + contact_vel_y**2)  # (N, n_feet)
    n_feet = foot_vel_w.size(1)

    # --- penalty per foot ---
    # 1 - exp(-speed/std): 0 when speed=0, increases with speed (approaches 1.0 as speed → ∞).
    # Non-contacted feet contribute 0 (no penalty for being in the swing phase).
    penalty_per_foot = 1.0 - torch.exp(-sliding_speed / std)  # (N, n_feet), range [0, 1)

    # Build a (num_sensor_bodies, n_feet) boolean mapping: which sensor entries correspond to which feet
    foot_to_sensor = torch.zeros(
        len(contact_sensor.body_names), n_feet, dtype=torch.bool, device=is_contact_all.device
    )
    for fname, sensor_local_id in feet_sensor_local.items():
        art_idx = resolved_names.index(fname)
        foot_to_sensor[sensor_local_id, art_idx] = True
    # Matrix multiply: (N, num_sensor_bodies) @ (num_sensor_bodies, n_feet) → (N, n_feet)
    contacted_per_foot = (is_contact_all.float() @ foot_to_sensor.float()).clip(max=1.0)  # (N, n_feet)
    contacted_per_foot = contacted_per_foot.bool()
    # Set non-contacted feet penalty to 0 (no penalty during swing phase)
    penalty_per_foot = torch.where(contacted_per_foot, penalty_per_foot, torch.zeros_like(penalty_per_foot))

    penalty = torch.mean(penalty_per_foot, dim=1)
    diagnostics.log_step(env, "reward.foot_sliding_exp", penalty)
    return penalty


def foot_lift_exp(
    env: ManagerBasedRLEnv,
    std: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    feet_body_names: list[str] | None = None,
    min_height: float = 0.05,
    contact_threshold: float = 0.5,
    command_name: str = "base_velocity",
    gate_on_velocity_command: bool = False,
) -> torch.Tensor:
    """
    @brief Reward feet that are lifted to at least ``min_height`` when not in contact.

    @details For each foot body that is **not** in contact with the ground, checks its COM
    height in the world frame. Returns a reward value between 0 (below threshold)
    and ~1 (well above threshold) using an exponential kernel.

    This only penalises low swing feet: contacting feet score the maximum (1.0), so it
    cannot reward stepping by itself. See GaitDiagonalCoordination for the term that does.
    It is neutral for contacted feet so it does not conflict with the foot sliding penalty.

    @param env The environment.
    @param std Standard deviation for the exponential kernel. Controls how quickly the reward decays as height drops
    below ``min_height``. Use ``sqrt(0.01)`` (= 0.1) as a starting point -- reward drops to ``exp(-1)`` ~ 0.37 when the
    foot is 10 cm below threshold.
    @param sensor_cfg Contact sensor configuration. The sensor must monitor all robot bodies so that body indices align
    between the sensor and the articulation. Commonly the same ``SceneEntityCfg`` used by ``undesired_contacts``.
    @param asset_cfg Articulation configuration for the robot. Used to access foot positions. Defaults to the "robot"
    asset.
    @param feet_body_names **Required**. List of rigid-body names for the foot end-effectors. Typical Go2 values:
    ``["FL_foot", "FR_foot", "RL_foot", "RR_foot"]``.
    @param min_height Minimum COM height (in meters) above the ground at which a foot begins to earn reward. Defaults to
    0.05 (5 cm).
    @param contact_threshold Minimum contact force magnitude (N) for a body to be considered in contact with the ground.
    @param command_name Command term read by the gate below.
    @param gate_on_velocity_command When True the result is multiplied by 1 only while a linear or angular velocity is
    commanded (lin_x, lin_y or ang_z non-zero) and is exactly 0 otherwise, so a standing or pitch/lean-only command is
    never paid for foot lift. Off by default so profiles trained before the gate existed reproduce. Note ``min_height``
    is compared with the foot sphere CENTRE (0.022 m on the ground), not the sole.
    @return Mean per-foot reward per env, in [0, 1]; feet in contact score 1, and the result is 0 where the gate is off.
    @throws ValueError feet_body_names is not given.
    @throws RuntimeError A resolved foot index is outside the articulation's bodies.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[sensor_cfg.name]

    # --- resolve feet body ids from names ---
    if feet_body_names is None:
        raise ValueError(
            "foot_lift_exp requires 'feet_body_names'. "
            "Pass the foot rigid-body names from your USD hierarchy, e.g. "
            "[\"FL_foot\", \"FR_foot\", \"RL_foot\", \"RR_foot\"]."
        )
    feet_list, resolved_names = asset.find_bodies(feet_body_names)
    num_art_bodies = asset.data.body_com_vel_w.shape[1]

    # Validate indices are in range
    for fid in feet_list:
        if fid < 0 or fid >= num_art_bodies:
            raise RuntimeError(
                f"Resolved foot body index {fid} is out of bounds [0, {num_art_bodies}). "
                f"feet_body_names={feet_body_names}, resolved_names={resolved_names}"
            )

    # --- map sensor body names → feet local sensor indices ---
    sensor_name_to_idx = {
        name: i for i, name in enumerate(contact_sensor.body_names)
    }
    feet_sensor_local: dict[str, int] = {}
    for fname in resolved_names:
        if fname in sensor_name_to_idx:
            feet_sensor_local[fname] = sensor_name_to_idx[fname]

    # --- non-contact detection ---
    net_forces = contact_sensor.data.net_forces_w
    is_contact_all = torch.norm(net_forces, dim=-1) > contact_threshold  # (N, num_sensor_bodies)

    # --- foot heights in world frame ---
    # body_com_pose_w: (N, num_bodies, 7) → [:, :, 2] is z-height
    foot_heights_w = asset.data.body_com_pose_w[:, feet_list, 2]  # (N, n_feet)

    # --- height-based reward ---
    # exponent clamped to <=0 (see gait_math.foot_lift_kernel): reward saturates at 1 at/above min_height instead of
    # growing past it, and decays toward 0 (never overflows to inf) the further a foot drags below it.
    reward_per_foot = gait_math.foot_lift_kernel(foot_heights_w, min_height, std)  # (N, n_feet), range (0, 1]
    diagnostics.log_step(env, "reward.foot_lift_exp", reward_per_foot)

    # Non-contacted feet (swing phase): reward based on height above threshold
    # Contacted feet (stance phase): reward = 1 (neutral)
    n_feet = len(resolved_names)
    foot_to_sensor = torch.zeros(
        len(contact_sensor.body_names), n_feet, dtype=torch.bool, device=is_contact_all.device
    )
    for fname, sensor_local_id in feet_sensor_local.items():
        art_idx = resolved_names.index(fname)
        foot_to_sensor[sensor_local_id, art_idx] = True

    contacted_per_foot = (is_contact_all.float() @ foot_to_sensor.float()).clip(max=1.0).bool()  # (N, n_feet)
    # Inverted: True for non-contacted (air) feet, False for contacted
    is_air = ~contacted_per_foot
    # Set contacted feet reward to 1.0 (neutral — neither reward nor penalty)
    reward_per_foot = torch.where(is_air, reward_per_foot, torch.ones_like(reward_per_foot))

    reward = torch.mean(reward_per_foot, dim=1)
    if gate_on_velocity_command:
        reward = reward * _velocity_commanded(env, command_name).float()
    return reward


def foot_swing_clearance(
    env: ManagerBasedRLEnv,
    feet_body_names: list[str],
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_height: float = 0.07,
    rest_height: float = 0.022,
    speed_scale: float = 0.1,
    foot_radius: float = 0.022,
) -> torch.Tensor:
    """
    @brief Penalize feet that move fast while close to the ground (dragging), only while a velocity is commanded.

    @details Value in [0, 1] (a penalty: use a negative weight): the mean over feet of ``shortfall * tanh(speed / speed_scale)``,
    where ``shortfall`` is how far the foot-sphere centre is below ``target_height`` as a fraction of the way up from
    ``rest_height`` (see ``gait_math.swing_clearance_penalty``). A planted foot costs ~0, a lifted swing foot costs 0 and a
    foot scuffing along the floor costs ~1. Unlike ``foot_sliding_exp`` it needs no contact flag, so a foot skimming just
    above the contact threshold is penalised too. Hard-gated on lin_x / lin_y / ang_z so standing and pitch/lean-only
    commands never see it.

    @param env The environment.
    @param feet_body_names Foot rigid-body names, e.g. ``["FL_foot", "FR_foot", "RL_foot", "RR_foot"]``.
    @param command_name Command term read by the gate.
    @param asset_cfg Articulation configuration for the robot. Defaults to the "robot" asset.
    @param target_height Foot-sphere CENTRE height (m) at which the penalty reaches 0; 0.07 is ~4.8 cm of sole clearance.
    @param rest_height Centre height of a foot resting on the ground (the foot radius).
    @param speed_scale Contact-point speed (m/s) at which ``tanh`` reaches 0.76.
    @param foot_radius Foot collision-sphere radius, used to cancel the rolling term in the contact-point velocity.
    @return Penalty per env, shape (num_envs,), in [0, 1].
    """
    asset: Articulation = env.scene[asset_cfg.name]
    feet_list, _ = asset.find_bodies(feet_body_names)
    _ = asset.data.body_com_vel_w  # trigger timestamped buffer refresh
    foot_vel_w = asset.data.body_com_vel_w[:, feet_list, :]  # (N, n_feet, 6): linear, angular
    # Contact-point velocity, same formula as foot_sliding_exp: removes the w x r term a leg rotating over a planted foot
    # would otherwise show as horizontal speed.
    vx = foot_vel_w[..., 0] - foot_radius * foot_vel_w[..., 4]
    vy = foot_vel_w[..., 1] + foot_radius * foot_vel_w[..., 3]
    speed = torch.sqrt(vx**2 + vy**2)
    foot_z = asset.data.body_com_pose_w[:, feet_list, 2]
    penalty = gait_math.swing_clearance_penalty(foot_z, speed, target_height, rest_height, speed_scale)
    penalty = penalty * _velocity_commanded(env, command_name).float()
    diagnostics.log_step(env, "reward.foot_swing_clearance", penalty)
    return penalty


def hip_crossing_l2(
    env: ManagerBasedRLEnv,
    joint_ids: list[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.4,
) -> torch.Tensor:
    """
    @brief Penalize lateral hip rotation that leads to leg crossing the midline.

    @details Each hip_roll joint controls the lateral swing of one leg. When the hip_roll
    angle is large in magnitude, the leg swings far to the side and risks crossing
    the robot's midline, which degrades gait stability. This reward applies an L2
    penalty scaled so that it only activates once the joint exceeds *threshold*
    radians.

    @param env The environment.
    @param joint_ids Indices of the hip_roll joints (one per leg). Must match the order used by the policy's observation
    vector.
    @param asset_cfg The robot to read.
    @param threshold Hip-roll magnitude at which the penalty begins to rise. Below this value the reward is zero; above
    it grows quadratically.
    @return Sum over the hip joints of the squared excess above threshold, per env.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    hip_angles = asset.data.joint_pos[:, joint_ids]
    penalty = torch.clamp(torch.abs(hip_angles) - threshold, min=0.0)
    penalty = torch.sum(torch.square(penalty), dim=1)
    diagnostics.log_step(env, "reward.hip_crossing_l2", penalty)
    return penalty

def _motion_blend(env: ManagerBasedRLEnv, command_name: str, cmd_scale: float) -> torch.Tensor:
    """
    @brief Smooth moving-vs-standing weight w in [0, 1], from the COMMAND only (never the robot's own motion).

    @details w = clamp(max(|v_xy| / cmd_scale, |w_z| / cmd_scale), 0, 1): exactly 0 for a zero command, 1 once the
    command reaches cmd_scale m/s (or rad/s). Gait terms are scaled by w and stand-still by 1 - w, so the
    robot is never rewarded for trotting when told to stand, while tiny non-zero commands (continuous
    sampling, heading-controller yaw) get a graded rather than all-or-nothing target.

    @param env The environment.
    @param command_name Command term to read (base_velocity).
    @param cmd_scale Command magnitude (m/s or rad/s) at which w reaches 1.
    @return w per env, in [0, 1].
    """
    cmd = env.command_manager.get_command(command_name)
    speed = torch.maximum(torch.norm(cmd[:, :2], dim=-1), torch.abs(cmd[:, 2]))
    return torch.clamp(speed / cmd_scale, 0.0, 1.0)


# Hard command gates (replace the graded _motion_blend for the stand/gait split). The stand reward is a bool
# mask on the WHOLE command (lin_x, lin_y, ang_z, pitch, lean): the instant any term is non-zero the policy must
# track it, not stand. Gait shaping is gated on the velocity terms only (a trot only applies when locomoting).
# 0.01 = the manual slider's resolution. Not 1e-4: the heading controller commands yaw = 0.5 * heading_error, which
# decays toward zero but is never exactly zero, so a tiny threshold would flip a settled env between the stand and
# gait regimes on numerical dust. Anything a human can set on the slider (>= 0.01) still counts as commanded.
_CMD_EPS = 1e-2


def _velocity_commanded(env: ManagerBasedRLEnv, command_name: str, eps: float = _CMD_EPS) -> torch.Tensor:
    """
    @brief True per env when any of lin_x / lin_y / ang_z is commanded non-zero.

    @param env The environment.
    @param command_name Command term to read (base_velocity).
    @param eps Smallest command magnitude that counts as commanded (0.01 = the manual slider's resolution).
    @return Boolean tensor (num_envs,).
    """
    cmd = env.command_manager.get_command(command_name)
    return (cmd[:, :3].abs() > eps).any(dim=-1)


def _any_commanded(env: ManagerBasedRLEnv, command_name: str, eps: float = _CMD_EPS) -> torch.Tensor:
    """
    @brief True per env when any of lin_x / lin_y / ang_z / pitch / lean is commanded non-zero.

    @param env The environment.
    @param command_name Command term to read (base_velocity).
    @param eps Smallest command magnitude that counts as commanded (0.01 = the manual slider's resolution).
    @return Boolean tensor (num_envs,).
    """
    cmd = env.command_manager.get_command(command_name)
    return (cmd[:, :5].abs() > eps).any(dim=-1)


class GaitDiagonalCoordination(ManagerTermBase):
    """
    @brief Dense reward for a trot: weight alternating between the FL+RR and FR+RL diagonals.

    @details With load share ``F_i / sum(F)`` per foot, ``s = share(FL+RR) - share(FR+RL)`` in [-1, 1]:
    ``|s|`` is instant credit (0 standing on four feet, ~0.3 for a 30% weight shift onto a diagonal, 1 for a
    pure trot stance), and ``1 - |EMA(s)|`` is an alternation factor (~1 when both diagonals take turns, ~0
    when always on one). Pace, bound, airborne and standing all score ~0. Because partial weight shifts earn
    partial credit, the policy can discover the gait incrementally. Scaled by the command blend weight
    (see _motion_blend), so it is 0 at a zero command.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        """
        @brief Resolve the two diagonal foot pairs on the contact sensor and set up the alternation EMA.

        @param cfg Reward term config; its params give sensor_cfg, diagonal_pairs and ema_time_constant.
        @param env The environment.
        @throws ValueError A diagonal pair does not resolve to exactly two sensor bodies.
        """
        super().__init__(cfg, env)
        sensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        pairs = cfg.params.get("diagonal_pairs", (("FL_foot", "RR_foot"), ("FR_foot", "RL_foot")))
        self._idx_a = sensor.find_bodies(list(pairs[0]))[0]
        self._idx_b = sensor.find_bodies(list(pairs[1]))[0]
        if len(self._idx_a) != 2 or len(self._idx_b) != 2:
            raise ValueError(f"diagonal_pairs {pairs} did not resolve to 2 sensor bodies each")
        self._ema = torch.zeros(env.num_envs, device=env.device)
        self._alpha = env.step_dt / cfg.params.get("ema_time_constant", 0.5)

    def reset(self, env_ids=None):
        """
        @brief Clear the alternation EMA for the reset environments.

        @param env_ids Environments being reset; None resets all.
        """
        if env_ids is None:
            self._ema.zero_()
        else:
            self._ema[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        command_name: str = "base_velocity",
        cmd_scale: float = 0.15,
        min_total_force: float = 1.0,
        diagonal_pairs=(("FL_foot", "RR_foot"), ("FR_foot", "RL_foot")),
        ema_time_constant: float = 0.5,
    ) -> torch.Tensor:
        """
        @brief Diagonal load-share credit times the alternation factor, given only while a velocity is commanded.

        @param env The environment.
        @param sensor_cfg Contact sensor covering the feet.
        @param command_name Command term to read (base_velocity).
        @param cmd_scale Unused; kept so existing configs still load.
        @param min_total_force Total diagonal force (N) below which the robot counts as airborne and scores 0.
        @param diagonal_pairs The two (foot, foot) diagonals; read once in __init__.
        @param ema_time_constant Time constant (s) of the alternation EMA; read once in __init__.
        @return Reward per env, in [0, 1].
        """
        sensor = env.scene.sensors[sensor_cfg.name]
        force = torch.norm(sensor.data.net_forces_w, dim=-1)  # (N, num_sensor_bodies)
        fa = force[:, self._idx_a].sum(dim=1)
        fb = force[:, self._idx_b].sum(dim=1)
        total = fa + fb
        airborne = total < min_total_force
        s = torch.where(airborne, torch.zeros_like(total), (fa - fb) / total.clamp(min=min_total_force))
        self._ema += self._alpha * (s - self._ema)
        # Hard-gated on the velocity command (full credit when locomoting, 0 when not); cmd_scale is unused now.
        reward = torch.abs(s) * (1.0 - torch.abs(self._ema)) * _velocity_commanded(env, command_name).float()
        diagnostics.log_step(env, "reward.gait_coordination", reward)
        return reward


def stand_still_default_pose(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    feet_body_names: list[str],
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_threshold: float = 1.0,
    pose_scale: float = 0.5,
    vel_scale: float = 0.1,
) -> torch.Tensor:
    """
    @brief Reward standing still -- zero velocity, four feet planted, default joint pose -- when the command is zero.

    @details
    ``feet_planted * default_pose * zero_vel``: feet_planted is the fraction of feet with contact force above
    ``contact_threshold`` (lifting any foot loses reward), default_pose is exp(-sum_j (q_j - q0_j)^2 /
    pose_scale) over all joints, and zero_vel is exp(-(vx^2 + vy^2 + yaw_rate^2) / vel_scale) so actually holding
    still (not drifting/creeping) is rewarded explicitly -- at vel_scale=0.1 a 0.1 m/s drift pays ~0.90, 0.2 m/s
    ~0.67. **Hard-gated to a fully zero command** (lin_x, lin_y, ang_z, pitch and lean all zero): the instant any
    term is commanded the reward is 0 and the policy must track that command instead (track_lin / track_ang /
    track_pitch / track_lean do the rewarding). There is no longer a pitch/lean exception -- a commanded
    pitch/lean is a tracking target, not a stand.

    @param env The environment.
    @param sensor_cfg Contact sensor covering the feet.
    @param feet_body_names Foot body names on the contact sensor.
    @param command_name Command term to read (base_velocity).
    @param asset_cfg The robot to read.
    @param contact_threshold Contact force (N) above which a foot counts as planted.
    @param pose_scale Kernel width for the joint-pose error (rad^2).
    @param vel_scale Kernel width for the planar and yaw velocity error.
    @return Reward per env, in [0, 1]; 0 whenever any command component is non-zero.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    feet_idx = sensor.find_bodies(feet_body_names)[0]
    planted = (torch.norm(sensor.data.net_forces_w[:, feet_idx], dim=-1) > contact_threshold).float().mean(dim=1)
    pose_err = torch.sum(torch.square(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    default_pose = torch.exp(-pose_err / pose_scale)
    # explicit zero-velocity factor: base-frame planar linear velocity + yaw rate
    vel = torch.cat([asset.data.root_lin_vel_b[:, :2], asset.data.root_ang_vel_b[:, 2:3]], dim=1)
    zero_vel = torch.exp(-torch.sum(torch.square(vel), dim=1) / vel_scale)
    reward = planted * default_pose * zero_vel * (~_any_commanded(env, command_name)).float()
    diagnostics.log_step(env, "reward.stand_still", reward)
    return reward


class action_jerk_l2(ManagerTermBase):
    """
    @brief Penalize the second difference of the policy action (jerk): ``sum_j (a_t - 2 a_{t-1} + a_{t-2})^2``.

    @details
    The first difference (``action_rate_l2``) penalizes any motion, so raising it to kill high-frequency chatter
    also flattens a clean 1-3 Hz trot (it was suppressing foot lift). The second difference instead weights high
    frequencies far more heavily: a smooth trot has small jerk, while a Nyquist (every-other-tick) limit cycle --
    the 24.9 Hz buzz seen on hardware 2026-11-04 -- is maximal. So this term targets the buzz specifically and
    lets ``action_rate_l2`` stay low. ``env.action_manager`` only keeps one previous action, so this caches the
    previous first-difference itself.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        """
        @brief Start with a zero previous action rate.

        @param cfg Reward term config.
        @param env The environment.
        """
        super().__init__(cfg, env)
        self._prev_rate = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)

    def reset(self, env_ids=None):
        """
        @brief Clear the stored action rate for the reset environments.

        @param env_ids Environments being reset; None resets all.
        """
        if env_ids is None:
            self._prev_rate.zero_()
        else:
            self._prev_rate[env_ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, max_value: float | None = None) -> torch.Tensor:
        """
        @brief Compute the action jerk and store this step's action rate for the next call.

        @param env The environment.
        @param max_value Upper bound on the returned value; None leaves it unclamped.
        @return Sum of squared jerk per env.
        """
        rate = env.action_manager.action - env.action_manager.prev_action
        jerk = rate - self._prev_rate
        self._prev_rate = rate.clone()
        reward = torch.sum(torch.square(jerk), dim=1)
        if max_value is not None:
            reward = torch.clamp(reward, max=max_value)
        diagnostics.log_step(env, "reward.action_jerk_l2", reward)
        return reward


class joint_torque_rate_l2(ManagerTermBase):
    """
    @brief Penalize the rate of change of applied joint torque: ``sum_j (tau_t - tau_{t-1})^2`` (Nm^2 per step^2).

    @details
    Targets actuator chatter directly. On hardware 2026-11-04 the torque-rate RMS was ~6 Nm/s during a clean gait
    but ~184 Nm/s during the buzz (~30x), so a quadratic penalty separates them strongly. Caches the previous
    applied torque (the articulation does not expose a rate).
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        """
        @brief Start with a zero previous applied torque.

        @param cfg Reward term config; params may name the asset_cfg.
        @param env The environment.
        """
        super().__init__(cfg, env)
        self._asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        asset: Articulation = env.scene[self._asset_cfg.name]
        self._prev_tau = torch.zeros(env.num_envs, asset.data.applied_torque.shape[1], device=env.device)

    def reset(self, env_ids=None):
        """
        @brief Clear the stored torque for the reset environments.

        @param env_ids Environments being reset; None resets all.
        """
        if env_ids is None:
            self._prev_tau.zero_()
        else:
            self._prev_tau[env_ids] = 0.0

    def __call__(
        self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), max_value: float | None = None
    ) -> torch.Tensor:
        """
        @brief Compute the change in applied torque and store this step's torque for the next call.

        @param env The environment.
        @param asset_cfg The robot to read.
        @param max_value Upper bound on the returned value; None leaves it unclamped.
        @return Sum of squared torque change per env.
        """
        asset: Articulation = env.scene[asset_cfg.name]
        tau = asset.data.applied_torque
        rate = tau - self._prev_tau
        self._prev_tau = tau.clone()
        reward = torch.sum(torch.square(rate), dim=1)
        if max_value is not None:
            reward = torch.clamp(reward, max=max_value)
        diagnostics.log_step(env, "reward.joint_torque_rate_l2", reward)
        return reward


def track_lin_vel_xy_exp_rel(
    env: ManagerBasedRLEnv,
    command_name: str,
    std_floor: float = 0.08,
    rel: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """
    @brief Linear-velocity tracking with a tolerance that scales with the commanded speed.

    @details
    ``exp(-|v_cmd - v|^2 / s^2)`` with ``s = max(std_floor, rel * |v_cmd|)``. A fixed std (Isaac Lab's
    ``track_lin_vel_xy_exp``) is lenient at low command: with std 0.5 a robot standing still scores 0.70 of the
    reward at a 0.3 m/s command and 0.96 at 0.1, so low-speed walking has almost no gradient and the policy stood
    still below ~0.3 m/s on hardware. With ``rel=0.5`` the tolerance is half the commanded speed: standing scores
    ~0.02 for any command >= 0.2 m/s, while at speed (>= 1 m/s) ``s`` equals the old std of 0.5, so high-speed
    behaviour is unchanged. ``std_floor`` keeps the kernel from collapsing for tiny commands.

    @param env The environment.
    @param command_name Command term to read (base_velocity).
    @param std_floor Smallest kernel width (m/s).
    @param rel Kernel width as a fraction of the commanded speed.
    @param asset_cfg The robot to read.
    @return Reward per env, in (0, 1].
    """
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    err = torch.sum(torch.square(cmd - asset.data.root_lin_vel_b[:, :2]), dim=1)
    s = torch.clamp(rel * torch.norm(cmd, dim=1), min=std_floor)
    return torch.exp(-err / s**2)


def track_ang_vel_z_exp_rel(
    env: ManagerBasedRLEnv,
    command_name: str,
    std_floor: float = 0.1,
    rel: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """
    @brief Yaw-rate tracking with a tolerance that scales with the commanded rate (see track_lin_vel_xy_exp_rel).

    @param env The environment.
    @param command_name Command term to read (base_velocity).
    @param std_floor Smallest kernel width (rad/s).
    @param rel Kernel width as a fraction of the commanded yaw rate.
    @param asset_cfg The robot to read.
    @return Reward per env, in (0, 1].
    """
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 2]
    err = torch.square(cmd - asset.data.root_ang_vel_b[:, 2])
    s = torch.clamp(rel * torch.abs(cmd), min=std_floor)
    return torch.exp(-err / s**2)


def standing_when_commanded(
    env: ManagerBasedRLEnv,
    command_name: str,
    eps: float = _CMD_EPS,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """
    @brief Scale-free, two-sided penalty for not moving at the commanded linear speed (fixes the low-speed dead zone).

    @details
    ``clamp(|(|v_cmd| - v . v_cmd_hat)| / |v_cmd|, 0, 1)``: the speed error along the command direction as a
    fraction of the commanded speed. Standing still scores 1.0 at ANY command size, so the pull off standstill is
    the same at 0.1 m/s as at 1 m/s (the earlier L1 deficit, in m/s, shrank with the command and was negligible at
    0.1 m/s; raising its weight made it huge at high speed and the policy fell and overshot). Overshoot and moving
    the wrong way are penalised too, clamped at 1, so the term is bounded in [0, 1] and needs no extra clamp. A
    robot tracking the command pays ~0. Hard-gated off for a zero linear command (standing envs are owned by
    stand_still_default_pose).

    @param env The environment.
    @param command_name Command term to read (base_velocity).
    @param eps Smallest command magnitude that counts as commanded (0.01 = the manual slider's resolution).
    @param asset_cfg The robot to read.
    @return Penalty per env, in [0, 1].
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    cmd_mag = torch.norm(cmd_xy, dim=1)
    safe_mag = cmd_mag.clamp(min=1e-6)
    cmd_hat = cmd_xy / safe_mag.unsqueeze(1)
    v_proj = (asset.data.root_lin_vel_b[:, :2] * cmd_hat).sum(dim=1)
    penalty = ((cmd_mag - v_proj).abs() / safe_mag).clamp(max=1.0) * (cmd_mag > eps).float()
    diagnostics.log_step(env, "reward.standing_when_commanded", penalty)
    return penalty


def track_ang_vel_deficit(
    env: ManagerBasedRLEnv,
    command_name: str,
    eps: float = _CMD_EPS,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """
    @brief One-sided L1 penalty for under-shooting the commanded yaw rate (rad/s).

    @details
    ``relu(|w_cmd| - max(0, w_z * sign(w_cmd)))``: the shortfall of yaw rate in the commanded turn direction.
    Secondary to the linear term (the observed dead zone is mainly linear), but keeps the "move when told"
    gradient symmetric for turning. Hard-gated off for a zero yaw command.

    @param env The environment.
    @param command_name Command term to read (base_velocity).
    @param eps Smallest command magnitude that counts as commanded (0.01 = the manual slider's resolution).
    @param asset_cfg The robot to read.
    @return Yaw-rate shortfall per env (rad/s), 0 or more.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd_z = env.command_manager.get_command(command_name)[:, 2]
    w_signed = (asset.data.root_ang_vel_b[:, 2] * torch.sign(cmd_z)).clamp(min=0.0)
    deficit = (cmd_z.abs() - w_signed).clamp(min=0.0) * (cmd_z.abs() > eps).float()
    diagnostics.log_step(env, "reward.track_ang_vel_deficit", deficit)
    return deficit


# ---------------------------------------------------------------------------------------------------------
# Clamped versions of the stock unbounded L2 penalties. Each is sum(x^2) with no upper bound, so a physics edge case
# (a large-but-finite joint velocity/torque that invalid_state does not catch) could produce a huge negative spike and
# destabilise PPO -- the same failure that forced base_height_l2_pitch's max_penalty. ``max_value`` is set well ABOVE
# the value a noisy-but-sane policy produces (so the gradient is untouched in normal operation) and far below a
# blow-up, bounding the worst-case per-step cost.
# ---------------------------------------------------------------------------------------------------------


def action_rate_l2_clamped(env: ManagerBasedRLEnv, max_value: float) -> torch.Tensor:
    """
    @brief isaaclab's action_rate_l2, clamped at max_value so a physics outlier cannot produce a huge penalty.

    @param env The environment.
    @param max_value Upper bound on the returned value.
    @return Per-env penalty, shape (num_envs,).
    """
    return torch.clamp(_stock.action_rate_l2(env), max=max_value)


def joint_vel_l2_clamped(
    env: ManagerBasedRLEnv, max_value: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """
    @brief isaaclab's joint_vel_l2, clamped at max_value so a physics outlier cannot produce a huge penalty.

    @param env The environment.
    @param max_value Upper bound on the returned value.
    @param asset_cfg The robot to read.
    @return Per-env penalty, shape (num_envs,).
    """
    return torch.clamp(_stock.joint_vel_l2(env, asset_cfg), max=max_value)


def joint_acc_l2_clamped(
    env: ManagerBasedRLEnv, max_value: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """
    @brief isaaclab's joint_acc_l2, clamped at max_value so a physics outlier cannot produce a huge penalty.

    @param env The environment.
    @param max_value Upper bound on the returned value.
    @param asset_cfg The robot to read.
    @return Per-env penalty, shape (num_envs,).
    """
    return torch.clamp(_stock.joint_acc_l2(env, asset_cfg), max=max_value)


def joint_torques_l2_clamped(
    env: ManagerBasedRLEnv, max_value: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """
    @brief isaaclab's joint_torques_l2, clamped at max_value so a physics outlier cannot produce a huge penalty.

    @param env The environment.
    @param max_value Upper bound on the returned value.
    @param asset_cfg The robot to read.
    @return Per-env penalty, shape (num_envs,).
    """
    return torch.clamp(_stock.joint_torques_l2(env, asset_cfg), max=max_value)
