# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""This sub-module contains the functions that are specific to the environment."""

from isaaclab.envs.mdp import *  # noqa: F401, F403

from .curriculums import *  # noqa: F401, F403

# Domain-randomisation events scaled by the curriculum difficulty (see mdp/events.py)
from .events import *  # noqa: F401, F403

# Joint position action with random control latency (see mdp/actions.py)
from .actions import DelayedJointPositionActionCfg  # noqa: F401

# Command slice for policies trained before the height command (used by play / eval)
from .observations import commands_head  # noqa: F401

# Extended command terms with pitch (lean) support
from .commands import (
    UniformVelocityCommandCfgWithPitch,
    UniformVelocityCommandWithPitch,
    get_pitch_command,
    get_lean_command,
)

# Pitch tracking reward
from .rewards import (
    track_pitch_exp,
    track_lean_exp,
    base_height_l1_pitch,
    hip_crossing_l2,
    foot_sliding_exp,
    foot_lift_exp,
    foot_swing_clearance,
    GaitDiagonalCoordination,
    stand_still_default_pose,
    action_jerk_l2,
    joint_torque_rate_l2,
    track_lin_vel_xy_exp_rel,
    track_ang_vel_z_exp_rel,
    standing_when_commanded,
    track_ang_vel_deficit,
    action_rate_l2_clamped,
    joint_vel_l2_clamped,
    joint_acc_l2_clamped,
    joint_torques_l2_clamped,  # noqa: F401
)

# Ground-relative terms for the Rough task (see mdp/terrain_rewards.py)
from .terrain_rewards import (  # noqa: F401
    base_height_ground,
    track_pitch_ground,
    track_lean_ground,
    lin_vel_z_ground,
    foot_stumble,
    foot_edge,
)

# Critic-only terrain observations (Rough task, see mdp/terrain_observations.py)
from .terrain_observations import terrain_heightmap, foot_contacts, foot_clearances  # noqa: F401

# Safety-net termination for non-finite (NaN/Inf) simulation state
from .terminations import foot_stuck, invalid_state, toppled  # noqa: F401

# Stock Isaac Lab locomotion termination: ends (as a truncation) an env whose robot nears the terrain edge
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import terrain_out_of_bounds  # noqa: F401

# The depth image as a D435 would give it (noise, holes, frame rate, latency)
from .depth_sensor import DefmDepthFeature, DepthImage, DepthImageFlat  # noqa: F401

# Per-step diagnostic file logging (see mdp/diagnostics.py)
from .diagnostics import (
    logged_base_lin_vel,
    logged_base_ang_vel,
    logged_projected_gravity,
    logged_joint_pos_rel,
    logged_joint_vel_rel,
    JointVelFiltered,
    logged_last_action,
    commands_obs,
    logged_generated_commands,  # noqa: F401
)
