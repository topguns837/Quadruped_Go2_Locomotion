# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

r"""
@brief Sim2sim: runs an exported Go2 policy (models/*/exported/policy.pt) in MuJoCo.

@details
MuJoCo stands in for the robot: its state is written into deploy_real.py's `LatestRobotState` in SDK motor order,
and the observation is built by deploy_real.py's own `build_observation` / `build_joint_index_maps`. So this checks
both the policy's transfer to a second physics engine and the hardware observation path, with no robot involved.

Actuation reproduces the training actuator (robot_cfg.py, explicit DCMotorCfg): the policy runs at 50 Hz
and the PD torque is recomputed every 0.005 s physics step (decimation 4), clipped by the DC motor torque-speed curve.

Supports both the current 50-dim policies (5-wide command: lin_x, lin_y, ang_z, pitch, lean -- no height command
or observation, see mdp/commands.py's module docstring for why) and the older committed 51/52-dim policies
(6-wide command, 52-dim additionally observing base_height), via OBS_LAYOUT below. Height is never a command any
more for either: it is tracked only as "actual height vs. a nominal target" in the summary table, matching how
height_penalty regulates it during training.

Interpreter: Isaac Sim's bundled Python (no Kit needed), or any Python with torch, mujoco, numpy, pyyaml:
    /workspace/isaaclab/_isaac_sim/python.sh src/sim2sim/sim2sim_mujoco.py --manual_commands
    /workspace/isaaclab/_isaac_sim/python.sh src/sim2sim/sim2sim_mujoco.py --headless \
        --scenario src/sim2sim/scenarios/basic.yaml
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime

import mujoco
import numpy as np
import torch
import yaml

_SIM2SIM_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(_SIM2SIM_DIR)
_REPO_ROOT = os.path.dirname(_SRC_DIR)
sys.path.insert(0, os.path.join(_SRC_DIR, "deploy"))
sys.path.insert(0, _SIM2SIM_DIR)

import deploy_real  # noqa: E402
import random_commands  # noqa: E402
from go2_model import build_model  # noqa: E402

DECIMATION = 4  # env_cfg.py
INIT_BASE_HEIGHT = 0.4  # UNITREE_GO2WITHARM_CFG.init_state.pos

# Per-joint-type motor limits as (effort_limit, saturation_effort, velocity_limit).
#
# "hardware" is the real robot, from Unitree's own go2_description.urdf: hip/thigh are 23.7 Nm at 30.1 rad/s,
# but the calf sits behind a 1.9169:1 knee reduction and is 45.43 Nm at 15.70 rad/s. The project USD carries
# exactly these values on its joint drives too. `robot_cfg.py` now configures these, so
# "hardware" is also what anything trained from here on is trained against -- use it for new policies.
#
# "legacy" is the single 23.5 Nm / 30.0 rad/s DCMotorCfg group that applied to all 12 joints before that fix,
# i.e. what the committed policies (models/9_10_26_vanilla, models/9_13_26_*) were actually trained against.
# Isaac Lab's own stock Go2 config had the same bug; see isaac-sim/IsaacLab PR #7564. Those policies rely on
# the weak calf saturating and destabilise without it (6 falls vs 0, see README), so run them under "legacy"
# to reproduce their training conditions, and under "hardware" to see what they would do on the real robot.
MOTOR_LIMITS = {
    "legacy": {"hip": (23.5, 23.5, 30.0), "thigh": (23.5, 23.5, 30.0), "calf": (23.5, 23.5, 30.0)},
    "hardware": {"hip": (23.7, 23.7, 30.1), "thigh": (23.7, 23.7, 30.1), "calf": (45.43, 45.43, 15.70)},
}

# Joint armature (rotor inertia, kg m^2). Matches `JOINT_ARMATURE` in robot_cfg.py, the nominal value the
# current training config applies (policies trained before 2026-10-13 used 0 and a PhysX speed clamp; see README).
# The real robot has rotor inertia (go2_description.urdf models 12 rotor links); 0.01 is Menagerie's Go2 value and is
# an assumption until measured. Override with --armature.
ARMATURE = 0.01
CONTACT_FORCE_THRESHOLD = 1.0  # N, body_contact / body_contact_arm terminations
FALL_MIN_HEIGHT = 0.12
SEGMENT_SETTLE_S = 1.0  # transient after each command change excluded from the tracking error
METRIC_NAMES = ["lin_x", "lin_y", "ang_z", "pitch", "lean", "height"]

# Per-policy observation layout, keyed by the exported policy's input dimension (read off its first Linear
# layer in load_policy, never guessed from the file path). "cmd_width" is how many floats manual_cmd/
# Segment.command must carry for THIS policy; "has_height_obs" is whether a base_height term is inserted
# between projected_gravity and velocity_commands (see deploy_real.build_observation).
#
#   50: current policies -- 5-wide command, no height observation (see mdp/commands.py's module docstring).
#   51: committed vanilla (models/9_10_26_vanilla) -- 6-wide command (height command, no height observation).
#   52: committed Round 3 (models/9_13_26_*) -- 6-wide command AND a base_height observation.
#
# Sim2sim's own canonical command is always 5-wide (see Segment/load_scenario/--manual_commands below); for
# a 51/52-dim policy the extra 6th ("height") slot is appended here from NOMINAL_HEIGHT_M["legacy"], never
# asked of the user/scenario -- there is no height command any more, see the module docstring.
# Single source of truth lives in deploy_real.py (deploy and sim2sim must agree); includes the current 47-dim
# layout (no base_lin_vel) plus the older 50/51/52 ones. See deploy_real.OBS_LAYOUT / policy_obs_layout.
OBS_LAYOUT = deploy_real.OBS_LAYOUT

# Fixed height target used only for the summary table's "height" error column and (for has_height_obs
# policies) the base_height observation itself -- NOT a command, see OBS_LAYOUT above.
#   "new" mirrors RewardsCfg.height_penalty's target_height in env_cfg.py (not
#     imported from there: that file needs Isaac Lab's full env-cfg machinery, which this script deliberately
#     avoids pulling in). Keep these in sync if either changes.
#   "legacy" mirrors the old DEFAULT_HEIGHT_M / lin_pos_z range midpoint the committed policies trained with.
NOMINAL_HEIGHT_M = {"new": 0.337, "legacy": 0.30}


# ---------------------------------------------------------------------------------------------------------
# Config / policy
# ---------------------------------------------------------------------------------------------------------


def load_sim_config(config_path: str, policy_path: str | None) -> deploy_real.DeployConfig:
    """
    @brief Same fields as deploy_real.load_config, minus the network interface.

    @param config_path Deploy profile YAML.
    @param policy_path Policy to use; None takes policy_path from the profile.
    @return DeployConfig with network_interface None.
    """
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    return deploy_real.DeployConfig(
        policy_path=policy_path or raw["policy_path"],
        control_dt=float(raw["control_dt"]),
        network_interface=None,
        action_scale=float(raw["action_scale"]),
        kp=float(raw["kp"]),
        kd=float(raw["kd"]),
        effort_limit=float(raw["effort_limit"]),
        isaac_joint_order=list(raw["isaac_joint_order"]),
        sdk_joint_order=list(raw["sdk_joint_order"]),
        default_joint_pos=dict(raw["default_joint_pos"]),
        # Both come from the deploy profile, exactly as deploy_real.load_config reads them. Leaving them out meant
        # MuJoCo ran every policy with no joint_vel low-pass and (for callers other than main) a single frame.
        history_length=int(raw.get("history_length", 1)),
        joint_vel_filter_hz=raw.get("joint_vel_filter_hz"),
    )


def load_policy(path: str, history_length: int = 1) -> tuple[torch.jit.ScriptModule, int]:
    """
    @brief Returns (policy, base_frame_dim). The net's input is base_frame_dim * history_length; see
    deploy_real.policy_obs_layout for the divisibility/known-layout checks (reused here).

    @param path Exported TorchScript policy.
    @param history_length Number of stacked frames.
    @return (policy in eval mode, single-frame input width).
    """
    policy = torch.jit.load(path, map_location="cpu")
    policy.eval()
    base_dim, _ = deploy_real.policy_obs_layout(policy, history_length)
    return policy, base_dim


# ---------------------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------------------


@dataclass
class Segment:
    """
    @brief One scenario segment: a fixed command held for a duration.
    """

    name: str
    duration: float
    command: list[float]  # [lin_x, lin_y, ang_z, pitch, lean] or [..., height]: the 6th (height, m) is optional


def load_scenario(path: str) -> list[Segment]:
    """
    @brief Read a scenario YAML (``segments: [{name, duration, command}]``). Fails with a message that names the file
    and the segment instead of a bare KeyError, and rejects segments that would silently do nothing.

    @param path Scenario YAML.
    @return The segments in order.
    @throws ValueError The file has no segments, a segment lacks a field, a command is not 5 or 6 wide, or a duration is
    not positive.
    """
    with open(path) as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict) or not isinstance(raw.get("segments"), list) or not raw["segments"]:
        raise ValueError(f"{path}: a scenario needs a non-empty 'segments:' list")
    segments = []
    for i, entry in enumerate(raw["segments"]):
        missing = [k for k in ("name", "duration", "command") if not isinstance(entry, dict) or k not in entry]
        if missing:
            raise ValueError(f"{path}: segment #{i} lacks {missing}")
        cmd = [float(v) for v in entry["command"]]
        if len(cmd) not in (5, 6):
            raise ValueError(f"Segment {entry['name']!r}: command must have 5 or 6 values (6th = height), got {len(cmd)}")
        duration = float(entry["duration"])
        if not duration > 0:
            raise ValueError(f"Segment {entry['name']!r}: duration must be > 0 s, got {duration}")
        segments.append(Segment(entry["name"], duration, cmd))
    return segments


# ---------------------------------------------------------------------------------------------------------
# MuJoCo robot
# ---------------------------------------------------------------------------------------------------------


class MujocoGo2:
    """
    @brief The Go2 in MuJoCo, driven like Isaac Lab drives it: DC-motor PD torques at the physics rate.

    @details Joints and actuators are looked up by name, so nothing depends on MuJoCo's own ordering.
    Also reports state in the deploy code's format and detects falls the way training terminates.
    """

    def __init__(
        self, model: mujoco.MjModel, cfg: deploy_real.DeployConfig, motor_limits: str = "hardware",
        joint_speed_cap: tuple[float, float, float] | None = None,
    ):
        """
        @brief Index the joints, set the motor limits and armature, and reset to the default pose.

        @param model Model from go2_model.build_model; its actuator ranges and armature are changed in place.
        @param cfg Deploy config: joint orders, default pose and kp/kd.
        @param motor_limits Key of MOTOR_LIMITS selecting the effort and velocity limits.
        @param joint_speed_cap Optional (hip, thigh, calf) hard joint-speed cap in rad/s; None for none.
        @throws ValueError The model lacks a joint named in cfg.
        """
        self.model = model
        self.data = mujoco.MjData(model)
        self.cfg = cfg

        # Per-name lookups, so nothing depends on MuJoCo's own joint/actuator ordering.
        mj_joint_names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)}
        missing = set(cfg.sdk_joint_order) - mj_joint_names
        if missing:
            raise ValueError(f"MuJoCo model has no joints named {sorted(missing)}")
        self.qpos_adr_sdk = np.array([model.jnt_qposadr[model.joint(n).id] for n in cfg.sdk_joint_order])
        self.dof_adr_sdk = np.array([model.jnt_dofadr[model.joint(n).id] for n in cfg.sdk_joint_order])
        joint_to_actuator = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
        self.act_idx_isaac = np.array([joint_to_actuator[model.joint(n).id] for n in cfg.isaac_joint_order])
        self.qpos_adr_isaac = np.array([model.jnt_qposadr[model.joint(n).id] for n in cfg.isaac_joint_order])
        self.dof_adr_isaac = np.array([model.jnt_dofadr[model.joint(n).id] for n in cfg.isaac_joint_order])

        # Per-joint motor limits, in Isaac joint order. The joint type is taken from the name, which the config's
        # own joint lists already guarantee is one of hip/thigh/calf.
        limits = MOTOR_LIMITS[motor_limits]
        self.motor_limits_name = motor_limits
        triples = [limits[n.split("_")[1]] for n in cfg.isaac_joint_order]
        self.effort_limit = np.array([t[0] for t in triples])
        self.saturation_effort = np.array([t[1] for t in triples])
        self.velocity_limit = np.array([t[2] for t in triples])
        # Isaac Lab DCMotor.__init__: the speed at which the torque-speed line crosses effort_limit.
        self.vel_at_effort_lim = self.velocity_limit * (1.0 + self.effort_limit / self.saturation_effort)
        model.actuator_ctrlrange[self.act_idx_isaac, 0] = -self.effort_limit
        model.actuator_ctrlrange[self.act_idx_isaac, 1] = self.effort_limit
        model.dof_armature[self.dof_adr_isaac] = ARMATURE

        # Optional hard joint-speed cap (rad/s per hip/thigh/calf), applied after every physics step. PhysX enforces a
        # per-joint maxJointVelocity from the USD (calf 15.70 rad/s, measured: Isaac's calf speed never exceeds it);
        # MuJoCo has no equivalent, so without this the same policy can spin joints to 60+ rad/s. None = off.
        self.joint_speed_cap = None
        if joint_speed_cap is not None:
            per_type = dict(zip(("hip", "thigh", "calf"), joint_speed_cap))
            self.joint_speed_cap = np.array([per_type[n.split("_")[1]] for n in cfg.isaac_joint_order])

        self.default_isaac = np.array([cfg.default_joint_pos[n] for n in cfg.isaac_joint_order])
        self.base_id = model.body("base").id
        self.floor_geom = model.geom("floor").id
        # Bodies whose ground contact ends an episode in training: base (+ head, part of base here) and the arm.
        body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(model.nbody)]
        self.fall_bodies = {self.base_id} | {i for i, name in enumerate(body_names) if name.startswith("arm_")}
        self.peak_torque = 0.0
        self.last_tau = np.zeros(12)  # applied torque of the last physics sub-step, Isaac joint order
        self.foot_geoms = [model.geom(n).id for n in ("FL", "FR", "RL", "RR")]  # Menagerie foot spheres
        self.reset()

    def reset(self) -> None:
        """
        @brief Put the robot at INIT_BASE_HEIGHT, upright, in the default joint pose.
        """
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [0.0, 0.0, INIT_BASE_HEIGHT]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[self.qpos_adr_isaac] = self.default_isaac
        mujoco.mj_forward(self.model, self.data)

    # --- state ---------------------------------------------------------------------------------------------

    @property
    def quat_wxyz(self) -> tuple[float, float, float, float]:
        """
        @brief Base orientation.

        @return Quaternion (w, x, y, z).
        """
        return tuple(float(v) for v in self.data.qpos[3:7])

    @property
    def base_height(self) -> float:
        """
        @brief Base height above the world origin.

        @return Height in m.
        """
        return float(self.data.qpos[2])

    def lin_vel_b(self) -> tuple[float, float, float]:
        """
        @brief Linear velocity of the base frame origin, in the base frame.

        @return (vx, vy, vz) in m/s.
        """
        # Free joint: qvel[0:3] is world-frame linear velocity, qvel[3:6] body-frame angular velocity.
        return deploy_real.quat_rotate_inverse_wxyz(self.quat_wxyz, tuple(float(v) for v in self.data.qvel[0:3]))

    def ang_vel_b(self) -> tuple[float, float, float]:
        """
        @brief Angular velocity of the base, in the base frame.

        @return (wx, wy, wz) in rad/s.
        """
        return tuple(float(v) for v in self.data.qvel[3:6])

    def lin_vel_com_b(self) -> tuple[float, float, float]:
        """
        @brief Velocity of the base body's CENTER OF MASS in the base frame -- what Isaac Lab's `base_lin_vel`
        observation is (`root_lin_vel_b` -> `root_com_lin_vel_b`). `lin_vel_b()` above is the body-frame ORIGIN velocity
        (MuJoCo free-joint qvel); they differ by omega x r(origin->COM). Trace/diagnostic use only.

        @return (vx, vy, vz) in m/s.
        """
        qvel = self.data.qvel
        r_world = self.data.xipos[self.base_id] - self.data.xpos[self.base_id]
        omega_world = self.data.xmat[self.base_id].reshape(3, 3) @ qvel[3:6]
        v_com_world = qvel[0:3] + np.cross(omega_world, r_world)
        return deploy_real.quat_rotate_inverse_wxyz(self.quat_wxyz, tuple(float(v) for v in v_com_world))

    def foot_normal_forces(self) -> np.ndarray:
        """
        @brief Normal contact force on each foot (FL, FR, RL, RR) against the floor, in N.

        @return Array of 4 forces in N.
        """
        forces = np.zeros(4)
        force = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for k, g in enumerate(self.foot_geoms):
                if g in (c.geom1, c.geom2) and self.floor_geom in (c.geom1, c.geom2):
                    mujoco.mj_contactForce(self.model, self.data, i, force)
                    forces[k] += abs(force[0])
        return forces

    def to_robot_state(self) -> deploy_real.LatestRobotState:
        """
        @brief MuJoCo state packed exactly like a LowState/SportModeState message would leave it (SDK motor order).

        @return A ready LatestRobotState.
        """
        state = deploy_real.LatestRobotState(len(self.cfg.sdk_joint_order))
        state.joint_pos = [float(v) for v in self.data.qpos[self.qpos_adr_sdk]]
        state.joint_vel = [float(v) for v in self.data.qvel[self.dof_adr_sdk]]
        state.quat_wxyz = self.quat_wxyz
        state.gyro = self.ang_vel_b()
        state.sportmode_velocity = self.lin_vel_b()
        state.ready = True
        state.last_update = time.monotonic()
        return state

    # --- actuation -----------------------------------------------------------------------------------------

    def dc_motor_torque(self, target_isaac: np.ndarray) -> np.ndarray:
        """
        @brief Isaac Lab IdealPDActuator.compute + DCMotor._clip_effort, for one physics step.

        @details Mirrors isaaclab/actuators/actuator_pd.py exactly, including two details that are easy to get wrong:
        the joint velocity is pre-clipped to `vel_at_effort_lim`, and only the outer side of each bound is
        clipped, so above `velocity_limit` max_effort goes negative and the motor is forced to brake.

        @param target_isaac Joint position targets in Isaac joint order (rad).
        @return Clipped joint torques in Isaac joint order (Nm).
        """
        q = self.data.qpos[self.qpos_adr_isaac]
        qd = self.data.qvel[self.dof_adr_isaac]
        tau = self.cfg.kp * (target_isaac - q) - self.cfg.kd * qd
        vel = np.clip(qd, -self.vel_at_effort_lim, self.vel_at_effort_lim)
        max_effort = np.minimum(self.saturation_effort * (1.0 - vel / self.velocity_limit), self.effort_limit)
        min_effort = np.maximum(self.saturation_effort * (-1.0 - vel / self.velocity_limit), -self.effort_limit)
        return np.clip(tau, min_effort, max_effort)

    def step(self, target_isaac: np.ndarray) -> None:
        """
        @brief Advance one control step: DECIMATION physics steps holding the same joint targets.

        @param target_isaac Joint position targets in Isaac joint order (rad).
        """
        for _ in range(DECIMATION):
            tau = self.dc_motor_torque(target_isaac)
            self.last_tau = tau
            self.peak_torque = max(self.peak_torque, float(np.max(np.abs(tau))))
            self.data.ctrl[self.act_idx_isaac] = tau
            mujoco.mj_step(self.model, self.data)
            if self.joint_speed_cap is not None:
                qd = self.data.qvel[self.dof_adr_isaac]
                self.data.qvel[self.dof_adr_isaac] = np.clip(qd, -self.joint_speed_cap, self.joint_speed_cap)

    # --- termination ---------------------------------------------------------------------------------------

    def fallen(self) -> str | None:
        """
        @brief Check the training termination conditions.

        @return Why the robot counts as fallen (non-finite state, too low, or base/arm on the ground), or None.
        """
        if not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
            return "non-finite state"
        if self.base_height < FALL_MIN_HEIGHT:
            return f"base height {self.base_height:.3f} m"
        force = np.zeros(6)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if self.floor_geom not in (contact.geom1, contact.geom2):
                continue
            other = contact.geom2 if contact.geom1 == self.floor_geom else contact.geom1
            body = int(self.model.geom_bodyid[other])
            if body in self.fall_bodies:
                mujoco.mj_contactForce(self.model, self.data, i, force)
                if abs(force[0]) > CONTACT_FORCE_THRESHOLD:
                    return f"{mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body)} touched the ground"
        return None


# ---------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------


@dataclass
class SegmentStats:
    """
    @brief Running squared errors, falls, peak torque and mean target of one segment.
    """

    name: str
    sq_err: dict[str, float] = field(default_factory=lambda: dict.fromkeys(METRIC_NAMES, 0.0))
    samples: int = 0
    falls: int = 0
    peak_torque: float = 0.0
    target_sum: np.ndarray = field(default_factory=lambda: np.zeros(12))  # Isaac order, rad

    def add_target(self, target: np.ndarray) -> None:
        """
        @brief Accumulate one step's joint targets, for the mean target offset.

        @param target Joint targets in Isaac order (rad).
        """
        self.target_sum += target

    def add(self, errors: dict[str, float]) -> None:
        """
        @brief Accumulate one steady-state step's errors.

        @param errors {metric name: error}.
        """
        for k, v in errors.items():
            self.sq_err[k] += v * v
        self.samples += 1

    def rms(self) -> dict[str, float]:
        """
        @brief RMS of each metric over the accumulated steps.

        @return {metric name: RMS}; NaN when no step was accumulated.
        """
        return {k: math.sqrt(v / self.samples) if self.samples else float("nan") for k, v in self.sq_err.items()}


def print_summary(
    stats: list[SegmentStats], policy_path: str, nominal_height: float,
    default_isaac: np.ndarray, joint_names: list[str],
) -> None:
    """
    @brief Print the per-segment RMS errors, falls, peak torque and largest mean target offset.

    @param stats One SegmentStats per segment.
    @param policy_path Policy that ran, for the title.
    @param nominal_height Height used when a segment commands none (m).
    @param default_isaac Default joint pose in Isaac order (rad).
    @param joint_names Joint names in Isaac order.
    """
    print(f"\n[SUMMARY] policy={policy_path} nominal_height={nominal_height:.3f} m")
    print(f"  steady-state RMS error (first {SEGMENT_SETTLE_S:.1f} s of each segment excluded)")
    print("  height error is actual vs. the COMMANDED height (nominal_height when a segment commands none)")
    print("  max_dev = largest mean joint-target offset from default_joint_pos (deg), worst joint in brackets")
    header = f"  {'segment':<16}" + "".join(f"{n:>9}" for n in METRIC_NAMES) + f"{'falls':>7}{'peak_tau':>10}  max_dev"
    print(header)
    for s in stats:
        rms = s.rms()
        dev = np.degrees(s.target_sum / max(s.samples, 1) - default_isaac)
        worst = int(np.argmax(np.abs(dev)))
        # A segment shorter than the settle window has no steady-state samples: say so instead of printing nan.
        errors = "".join(f"{rms[n]:>9.3f}" if not math.isnan(rms[n]) else f"{'n/a':>9}" for n in METRIC_NAMES)
        print(
            f"  {s.name:<16}{errors}{s.falls:>7d}{s.peak_torque:>10.1f}  {dev[worst]:+6.1f} [{joint_names[worst]}]"
        )
    print(f"  total falls: {sum(s.falls for s in stats)}")


def close_viewer(viewer, viewer_threads: set[threading.Thread], timeout_s: float = 5.0) -> None:
    """
    @brief Close the passive viewer and wait for its render thread to exit.

    @details
    `Handle.close()` only requests an exit; the viewer's daemon thread keeps rendering for a moment and then tears
    down its GL context. Returning straight away lets interpreter shutdown run glfw's atexit `glfw.terminate()`
    while that thread is still inside GLFW, which segfaults (reproduced in the container, faulthandler trace in
    mujoco/viewer.py `_launch_internal` vs glfw `terminate`). Joining the thread first removes the race.

    @param viewer Passive viewer handle.
    @param viewer_threads The viewer's render threads to join.
    @param timeout_s Seconds to wait for each thread.
    """
    viewer.close()
    for thread in viewer_threads:
        thread.join(timeout=timeout_s)


# ---------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------


def parse_args():
    """
    @brief Parse the sim2sim command line.

    @return Parsed argparse namespace.
    """
    parser = argparse.ArgumentParser(description="Run an exported Go2 policy in MuJoCo (sim2sim).")
    parser.add_argument("--config", default=os.path.join(_SRC_DIR, "deploy", "profiles", "go2_locomotion.yaml"))
    parser.add_argument("--policy", default=None, help="Exported policy.pt (default: policy_path in --config).")
    parser.add_argument(
        "--height_source",
        choices=["true", "constant"],
        default="true",
        help="Only affects a 52-dim (Round 3) policy's base_height OBSERVATION input: 'true' = simulated height, "
        "'constant' = the legacy hardware stand-in NOMINAL_HEIGHT_M['legacy']. Ignored for every other policy "
        "(50/51-dim), which have no height observation at all -- see OBS_LAYOUT.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--scenario", default=None, help="YAML list of command segments (see src/sim2sim/scenarios/).")
    source.add_argument("--manual_commands", action="store_true", help="Drive commands from the slider GUI.")
    source.add_argument(
        "--random_seed", type=int, default=None,
        help="Drive the run with a seeded RANDOM command schedule (every component uniform over the training "
        "range, ~12%% all-zero segments; see src/sim2sim/random_commands.py). Use --save_scenario to write the schedule "
        "out so Isaac (play.py --scenario) can replay the identical commands.",
    )
    parser.add_argument("--random_segments", type=int, default=20, help="Number of random segments.")
    parser.add_argument("--random_segment_s", type=float, default=4.0, help="Seconds per random segment.")
    parser.add_argument(
        "--random_scale", type=float, default=1.0,
        help="Multiply every training command range by this (1.0 = the full training range).",
    )
    parser.add_argument(
        "--save_scenario", default=None, help="With --random_seed: also write the generated schedule to this YAML."
    )
    parser.add_argument("--command_file", default="/tmp/manual_command.json")
    parser.add_argument(
        "--duration", type=float, default=None,
        help="Run length in seconds without --scenario. Default: 60s for a zero-command run, or run "
        "indefinitely (until the viewer window is closed / Ctrl+C) with --manual_commands.",
    )
    parser.add_argument("--headless", action="store_true", help="No viewer; runs as fast as possible.")
    parser.add_argument("--live_plot", action="store_true", help="TensorBoard log to logs/sim2sim_dashboard/.")
    parser.add_argument("--no_reset", action="store_true", help="Stop at the first fall instead of resetting.")
    parser.add_argument(
        "--motor_limits",
        choices=sorted(MOTOR_LIMITS),
        default="hardware",
        help="'hardware' (default) = the real robot's per-joint values, which robot_cfg.py now also "
        "trains against (calf 45.43 Nm / 15.70 rad/s); 'legacy' = the single 23.5 Nm / 30 rad/s group the "
        "committed pre-fix policies were trained with. See MOTOR_LIMITS.",
    )
    parser.add_argument("--armature", type=float, default=None, help=f"Joint armature kg m^2 (default {ARMATURE}).")
    parser.add_argument(
        "--action_delay", type=int, default=0,
        help="Apply each policy target this many control steps (20 ms) late, like the training action latency "
        "(0..2 in training). Default 0.",
    )
    parser.add_argument(
        "--floor_solref", type=float, nargs=2, default=None, metavar=("TIMECONST", "DAMPRATIO"),
        help="Soften the floor contact (MuJoCo default 0.02 1.0) to emulate a compliant surface such as the mat "
        "used in hardware tests, e.g. 0.06 0.5. Default: rigid.",
    )
    parser.add_argument(
        "--obs_delay", type=int, default=0,
        help="Feed the policy the proprioceptive state (joint pos/vel, gyro, gravity) from this many control steps "
        "(20 ms) ago, emulating hardware sensor latency. last_action is NOT delayed (the policy remembers what it "
        "sent). Used to reproduce the 24.9 Hz hardware buzz in sim. Default 0.",
    )
    parser.add_argument(
        "--joint_speed_cap", type=float, nargs=3, default=None, metavar=("HIP", "THIGH", "CALF"),
        help="Hard-clip joint speeds (rad/s) per joint type after every physics step, emulating PhysX's "
        "maxJointVelocity, which Isaac enforces and MuJoCo lacks (see MujocoGo2). E.g. 30.1 30.1 15.7.",
    )
    parser.add_argument(
        "--trace_out", default=None,
        help="Write a per-control-step .npz trace (obs, action, joint/root state, torque, foot forces) for "
        "comparing against an Isaac trace; see src/sim2sim/compare_traces.py. Off by default.",
    )
    parser.add_argument(
        "--obs_noise", type=float, default=0.0,
        help="Add additive uniform observation noise each step, as this multiple of TRAINING noise amplitudes "
        "(base_ang_vel ±0.2, projected_gravity ±0.05, joint_pos ±0.01, joint_vel ±1.5; none on command/last_action). "
        "0 = clean (default). 1.0 = training level. Tests whether sensor-noise amplification causes the ~25 Hz buzz.",
    )
    parser.add_argument("--obs_noise_seed", type=int, default=0, help="Seed for --obs_noise RNG (reproducibility).")
    parser.add_argument(
        "--jv_noise_scale", type=float, default=1.0,
        help="Extra multiplier on ONLY the joint-velocity observation noise (on top of --obs_noise). <1 emulates "
        "filtering/denoising dq before the policy; tests whether quieter dq removes the buzz. Default 1.0.",
    )
    parser.add_argument(
        "--action_lpf_hz", type=float, default=0.0,
        help="Low-pass (EMA) the policy ACTION before it becomes the joint target, at this cutoff (Hz). 0 = off. "
        "Emulates a deploy-side output filter. last_action fed back to the policy stays the raw output.",
    )
    parser.add_argument("--kp", type=float, default=None, help="Override the config PD stiffness (default: config kp).")
    parser.add_argument(
        "--kd", type=float, default=None,
        help="Override the config PD damping (default: config kd=0.8). Higher kd damps the ~25 Hz buzz; note it is a "
        "sim-to-real mismatch vs the training kd unless you also retrain.",
    )
    parser.add_argument("--save_xml", default=None, help="Write the compiled MuJoCo model to this XML path and exit.")
    parser.add_argument(
        "--history_length", type=int, default=None,
        help="Number of observation frames the policy stacks (training's HISTORY_LENGTH). Default: read from the "
        "config's history_length, else 1. Must match the policy, or its input dim won't divide evenly.",
    )
    return parser.parse_args()


def main():
    """
    @brief CLI entry point: run the scenario with the policy in MuJoCo, print the summary and save traces.
    """
    args = parse_args()

    global ARMATURE
    if args.armature is not None:
        ARMATURE = args.armature
    model, spec = build_model(floor_solref=tuple(args.floor_solref) if args.floor_solref else None)
    if args.save_xml:
        with open(args.save_xml, "w") as f:
            f.write(spec.to_xml())
        print(f"[INFO] Wrote {args.save_xml}")
        return

    with open(args.config) as f:
        raw_cfg = yaml.safe_load(f)
    policy_path = args.policy or raw_cfg["policy_path"]
    if not os.path.isabs(policy_path):
        policy_path = os.path.join(_REPO_ROOT, policy_path)
    # History length: CLI > config's history_length > 1. Must match the policy (load_policy asserts obs_dim divides).
    history_length = args.history_length if args.history_length is not None else int(raw_cfg.get("history_length", 1))
    policy, obs_dim = load_policy(policy_path, history_length)
    layout = OBS_LAYOUT[obs_dim]
    # "legacy" = the old policies that carried base_lin_vel and/or a base_height OBSERVATION (51/52). The new
    # 48-dim height-command policy (cmd_width 6, no lin_vel, no height obs) is NOT legacy: its height is a real
    # command, defaulting to the new nominal. 47/50 have no height command at all.
    is_legacy = layout["has_lin_vel"] or layout["has_height_obs"]
    nominal_height = NOMINAL_HEIGHT_M["legacy" if is_legacy else "new"]
    cfg = load_sim_config(args.config, policy_path)
    cfg.history_length = history_length  # --history_length on the command line wins over the profile
    # PD-gain overrides for the kd damping sweep (default: keep the config's values). Raising kd above the
    # training value (0.8) damps the ~25 Hz limit cycle but is a sim-to-real mismatch -- see the plan.
    if args.kp is not None:
        cfg.kp = args.kp
    if args.kd is not None:
        cfg.kd = args.kd
    sdk_to_isaac, _ = deploy_real.build_joint_index_maps(cfg)
    # Per-element additive observation-noise amplitudes matching TRAINING (ObservationsCfg Unoise), in
    # build_observation's term order, so --obs_noise injects the sensor noise the sim normally has off. Tests
    # whether the policy amplifies sensor noise into the ~25 Hz buzz. Only ang_vel/gravity/joint_pos/joint_vel noisy.
    noise_amp = None
    noise_rng = None
    if args.obs_noise > 0.0:
        term_amp = {"base_lin_vel": 0.0, "base_ang_vel": 0.2, "projected_gravity": 0.05, "base_height": 0.0,
                    "command": 0.0, "joint_pos": 0.01, "joint_vel": 1.5, "last_action": 0.0}
        amp = []
        if layout["has_lin_vel"]:
            amp += [term_amp["base_lin_vel"]] * 3
        amp += [term_amp["base_ang_vel"]] * 3 + [term_amp["projected_gravity"]] * 3
        if layout["has_height_obs"]:
            amp += [term_amp["base_height"]]
        amp += [term_amp["command"]] * layout["cmd_width"] + [term_amp["joint_pos"]] * 12 \
            + [term_amp["joint_vel"]] * 12 + [term_amp["last_action"]] * 12
        assert len(amp) == obs_dim, (len(amp), obs_dim)
        noise_amp = torch.tensor(amp, dtype=torch.float32) * args.obs_noise
        # scale ONLY the joint_vel block (12 wide) for the "quieter dq" test
        jv_start = (3 if layout["has_lin_vel"] else 0) + 6 + (1 if layout["has_height_obs"] else 0) \
            + layout["cmd_width"] + 12
        noise_amp[jv_start:jv_start + 12] *= args.jv_noise_scale
        noise_rng = torch.Generator().manual_seed(args.obs_noise_seed)
    # Deploy-side action low-pass (EMA) test: cutoff -> per-step smoothing coefficient.
    action_lpf_alpha = None
    if args.action_lpf_hz > 0.0:
        action_lpf_alpha = 1.0 - float(np.exp(-2.0 * np.pi * args.action_lpf_hz * cfg.control_dt))
    robot = MujocoGo2(model, cfg, motor_limits=args.motor_limits, joint_speed_cap=args.joint_speed_cap)
    default_isaac = robot.default_isaac.tolist()
    height_source_note = f" (obs source: {args.height_source})" if layout["has_height_obs"] else ""
    print(
        f"[INFO] policy={policy_path} obs_dim={obs_dim}x{history_length}(stacked) cmd_width={layout['cmd_width']} "
        f"has_height_obs={layout['has_height_obs']}{height_source_note} nominal_height={nominal_height:.3f} m "
        f"mass={float(np.sum(model.body_mass)):.2f} kg dt={model.opt.timestep} decimation={DECIMATION} "
        f"kp={cfg.kp} kd={cfg.kd} "
        f"motor_limits={args.motor_limits} (calf {robot.effort_limit[-1]:.2f} Nm @ "
        f"{robot.velocity_limit[-1]:.2f} rad/s) armature={ARMATURE} action_delay={args.action_delay} obs_delay={args.obs_delay} "
        f"joint_speed_cap={args.joint_speed_cap if args.joint_speed_cap else 'off'}"
    )

    if args.scenario:
        segments = load_scenario(args.scenario)
    elif args.random_seed is not None:
        raw = random_commands.generate_segments(
            args.random_seed, args.random_segments, args.random_segment_s, scale=args.random_scale
        )
        segments = [Segment(s["name"], s["duration"], s["command"]) for s in raw]
        if args.save_scenario:
            random_commands.write_scenario(
                args.save_scenario, raw,
                f"Random command schedule: seed={args.random_seed} segments={args.random_segments} "
                f"segment_s={args.random_segment_s} scale={args.random_scale}",
            )
            print(f"[INFO] Wrote random schedule to {args.save_scenario}")
    else:
        if args.duration is not None:
            duration = args.duration
        elif args.manual_commands:
            duration = 24 * 60 * 60  # effectively indefinite for an interactive session; Ctrl+C/close to stop
        else:
            duration = 60.0
        segments = [Segment("manual" if args.manual_commands else "zero", duration, [0, 0, 0, 0, 0])]
    manual_buf = None
    if args.manual_commands:
        manual_buf = deploy_real.ManualCommandBuffer()
        threading.Thread(
            target=deploy_real._manual_command_file_poll_loop, args=(manual_buf, args.command_file), daemon=True
        ).start()
        deploy_real.launch_slider(args.command_file)

    writer = None
    if args.live_plot:
        from torch.utils.tensorboard import SummaryWriter

        log_dir = os.path.join(_REPO_ROOT, "logs", "sim2sim_dashboard", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        writer = SummaryWriter(log_dir=log_dir)
        print(f"[INFO] Live plot: {log_dir}")

    viewer = None
    viewer_threads: set[threading.Thread] = set()
    if not args.headless:
        import mujoco.viewer

        threads_before = set(threading.enumerate())
        viewer = mujoco.viewer.launch_passive(model, robot.data)
        viewer_threads = set(threading.enumerate()) - threads_before
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = robot.base_id
        viewer.cam.distance = 2.0

    trace = None
    if args.trace_out:
        trace = {k: [] for k in ("obs", "action", "target", "joint_pos", "joint_vel", "torque", "root_pos", "root_quat",
                                 "lin_vel_origin_b", "lin_vel_com_b", "ang_vel_b", "foot_force", "command", "fell")}
    try:
        dt = cfg.control_dt
        last_action = [0.0] * 12
        action_sent = np.zeros(12)  # EMA state for --action_lpf_hz (the smoothed action that forms the target)
        target_history: list[np.ndarray] = [robot.default_isaac.copy()] * (args.action_delay + 1)
        state_history: list = []
        obs_history = deploy_real.ObsHistory(  # stacks the last H single frames in Isaac Lab's layout (see deploy_real)
            history_length, deploy_real.frame_term_widths(obs_dim, layout))
        # joint_vel EMA low-pass, identical to deploy_real / the training obs term (None cutoff = passthrough).
        jv_filter = deploy_real.ObsEmaFilter(cfg.joint_vel_filter_hz, cfg.control_dt)
        stats: list[SegmentStats] = []
        step = 0
        stop = False
        for seg in segments:
            seg_stats = SegmentStats(seg.name)
            stats.append(seg_stats)
            robot.peak_torque = 0.0
            print(f"[SEGMENT] {seg.name}: {seg.duration:.1f} s, cmd={seg.command}")
            for k in range(round(seg.duration / dt)):
                tick_start = time.monotonic()
                cmd = manual_buf.get() if manual_buf else list(seg.command)
                # Commanded stance height: the scenario/slider's 6th value if given, else this policy's nominal.
                # For a 6-wide policy build_observation receives it as the 6th command; a 5-wide policy ignores it.
                commanded_height = cmd[5] if len(cmd) == 6 else nominal_height
                manual_cmd = deploy_real.command_for_layout(cmd, layout, commanded_height)
                base_height_obs = None
                if layout["has_height_obs"]:
                    base_height_obs = robot.base_height if args.height_source == "true" else nominal_height
                state_history.append(robot.to_robot_state())
                if len(state_history) > args.obs_delay + 1:
                    state_history.pop(0)
                frame = deploy_real.build_observation(
                    cfg, state_history[0], sdk_to_isaac, default_isaac, manual_cmd, last_action,
                    base_height=base_height_obs, include_base_lin_vel=layout["has_lin_vel"],
                    joint_vel_filter=jv_filter,
                )
                if noise_amp is not None:
                    # additive uniform noise U(-amp, amp) per element, as in training (enable_corruption),
                    # applied PER FRAME before stacking -- Isaac Lab's ObservationManager corrupts each frame as it
                    # is pushed into the history, so the noise must go on the single frame, not the stacked vector.
                    frame = frame + (torch.rand(frame.shape, generator=noise_rng) * 2.0 - 1.0) * noise_amp
                obs = obs_history.push_and_stack(frame)  # (1, base_dim) -> (1, base_dim * history_length)
                with torch.inference_mode():
                    action = policy(obs)[0].numpy()
                # deploy-side output low-pass: the MOTOR target uses the filtered action; last_action fed back to
                # the policy stays the raw output (the policy "remembers what it decided", as in training).
                if action_lpf_alpha is not None:
                    action_sent = action_sent + action_lpf_alpha * (action - action_sent)
                else:
                    action_sent = action
                target = robot.default_isaac + cfg.action_scale * action_sent
                target_history.append(target)
                robot.step(target_history[max(0, len(target_history) - 1 - args.action_delay)])
                if len(target_history) > args.action_delay + 1:
                    target_history.pop(0)
                last_action = action.tolist()
                if trace is not None:
                    q_isaac = robot.data.qpos[robot.qpos_adr_isaac]
                    trace["obs"].append(obs[0].numpy().copy())
                    trace["action"].append(action.copy())
                    trace["target"].append(target.copy())
                    trace["joint_pos"].append(q_isaac.copy())
                    trace["joint_vel"].append(robot.data.qvel[robot.dof_adr_isaac].copy())
                    trace["torque"].append(robot.last_tau.copy())
                    trace["root_pos"].append(robot.data.qpos[0:3].copy())
                    trace["root_quat"].append(robot.data.qpos[3:7].copy())
                    trace["lin_vel_origin_b"].append(np.array(robot.lin_vel_b()))
                    trace["lin_vel_com_b"].append(np.array(robot.lin_vel_com_b()))
                    trace["ang_vel_b"].append(np.array(robot.ang_vel_b()))
                    trace["foot_force"].append(robot.foot_normal_forces())
                    trace["command"].append(np.array(cmd, dtype=float))

                lin_vel = robot.lin_vel_b()
                ang_vel_z = robot.ang_vel_b()[2]
                lean, pitch = deploy_real.quat_to_pitch_lean(robot.quat_wxyz)
                if k * dt >= SEGMENT_SETTLE_S:
                    seg_stats.add(
                        {
                            "lin_x": lin_vel[0] - cmd[0],
                            "lin_y": lin_vel[1] - cmd[1],
                            "ang_z": ang_vel_z - cmd[2],
                            "pitch": pitch - cmd[3],
                            "lean": lean - cmd[4],
                            "height": robot.base_height - commanded_height,
                        }
                    )
                    seg_stats.add_target(target)
                if writer is not None:
                    # deploy_real.log_live_plot covers the 5 velocity/pitch/lean tags; height is logged here
                    # directly (deploy_real's version no longer carries height tags at all -- real hardware
                    # has no height measurement to plot -- but sim2sim, unlike real hardware, CAN measure it).
                    deploy_real.log_live_plot(writer, step, cmd, lin_vel, ang_vel_z, pitch, lean)
                    writer.add_scalar("Metrics/base_velocity/cmd_height", commanded_height, step)
                    writer.add_scalar("Metrics/base_velocity/actual_height", robot.base_height, step)
                step += 1

                reason = robot.fallen()
                if trace is not None:
                    trace["fell"].append(1.0 if reason else 0.0)
                if reason:
                    seg_stats.falls += 1
                    print(f"[FALL] {seg.name} t={k * dt:.2f} s: {reason}")
                    if args.no_reset:
                        stop = True
                        break
                    robot.reset()
                    last_action = [0.0] * 12
                    jv_filter.reset()
                    obs_history.reset()  # mirror Isaac Lab clearing the history buffer on episode reset
                    state_history.clear()

                if viewer is not None:
                    if not viewer.is_running():
                        stop = True
                        break
                    viewer.sync()
                    time.sleep(max(0.0, dt - (time.monotonic() - tick_start)))
            seg_stats.peak_torque = robot.peak_torque
            if stop:
                break

        print_summary(stats, policy_path, nominal_height, robot.default_isaac, cfg.isaac_joint_order)
    finally:
        if trace is not None and trace["obs"]:
            np.savez_compressed(
                args.trace_out, dt=cfg.control_dt, joint_names=np.array(cfg.isaac_joint_order),
                **{k: np.stack(v) for k, v in trace.items()},
            )
            print(f"[INFO] Wrote trace ({len(trace['obs'])} steps) to {args.trace_out}")
        if viewer is not None:
            close_viewer(viewer, viewer_threads)
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    main()
