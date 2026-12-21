# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Extended command generator with pitch (lean) command for quadruped locomotion."""

from __future__ import annotations

import copy
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from typing import ClassVar

import isaaclab.utils.math as math_utils
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG, RED_ARROW_X_MARKER_CFG
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils import configclass

from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg as _UVCCfg

from . import terrain_curriculum_math as tcm
from .height_command import pad_command, sample_target_height

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


# Step 1: Define the command class first (no forward reference issues)
class UniformVelocityCommandWithPitch(UniformVelocityCommand):
    """Command generator that extends UniformVelocityCommand with target pitch, lean and base height.

    The command buffer has shape (num_envs, 6) with components:
    [lin_vel_x, lin_vel_y, ang_vel_z, target_pitch, target_lean, target_height]

    Height is a command and a reward target, never an observation of the ACTUAL height: the policy sees the
    commanded height (known on the robot, like the velocity command) and is rewarded against the simulator's
    ground-truth ``root_pos_w[:, 2]`` (mdp.rewards.base_height_l1_pitch). It is therefore open-loop on hardware --
    the real robot has no reliable base-height measurement, so the policy must infer the achieved height from
    proprioception. See mdp/height_command.py.

    Unlike the other components, height is NOT zeroed for standing envs (a standing robot still has a stance
    height to hold). Note the parent's _update_command zeroes the WHOLE row of a standing env, so height is
    re-assigned from its own buffer afterwards, exactly as pitch/lean are.
    """

    def __init__(self, cfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        # Extend command buffer from (N, 3) to (N, 6): [vx, vy, wz, pitch, lean, height]
        new_cmd = torch.zeros(self.num_envs, 6, device=self.device)
        new_cmd[:, :3] = self.vel_command_b
        new_cmd[:, 5] = self.cfg.nominal_height
        del self.vel_command_b
        self.vel_command_b = new_cmd
        # Target pitch buffer
        self.target_pitch = torch.zeros(self.num_envs, device=self.device)
        self.target_lean  = torch.zeros(self.num_envs, device=self.device)
        self.target_height = torch.full((self.num_envs,), float(self.cfg.nominal_height), device=self.device)
        # Commanded-value metrics: logged/printed the same way as the
        # inherited error_vel_xy/error_vel_yaw metrics (Metrics/base_velocity/*
        # in the RSL-RL console table and TensorBoard), so the raw command
        # vector is visible alongside reward/error during training.
        self.metrics["cmd_lin_vel_x"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["cmd_lin_vel_y"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["cmd_ang_vel_z"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["cmd_pitch"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["cmd_lean"] = torch.zeros(self.num_envs, device=self.device)
        # cmd_height is the commanded height (vel_command_b[:, 5]); the "Height: commanded vs actual" dashboard
        # panel in live_dashboard.py reads it next to actual_height.
        self.metrics["cmd_height"] = torch.zeros(self.num_envs, device=self.device)
        # Achieved-velocity metrics: lets a viewer plot commanded vs. actual on the same chart
        # instead of only seeing the tracking-error magnitude (error_vel_xy/error_vel_yaw).
        self.metrics["actual_lin_vel_x"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["actual_lin_vel_y"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["actual_ang_vel_z"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["actual_pitch"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["actual_lean"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["actual_height"] = torch.zeros(self.num_envs, device=self.device)
        # Manual command override (see enable_manual_override/set_manual_command) -- used by play.py's
        # --manual_commands mode to replace automatic resampling with an exact, user-typed command.
        # Off by default: training and the existing random-command play mode are unaffected.
        self.manual_override = False
        # Terrain curriculum: distance commanded and distance covered along the command, summed over the episode
        # (read by terrain_levels_progress when the episode ends, zeroed on reset)
        self.progress_commanded = torch.zeros(self.num_envs, device=self.device)
        self.progress_covered = torch.zeros(self.num_envs, device=self.device)
        self._sampled_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self.manual_command = torch.tensor(
            pad_command([0.0] * 5, self.cfg.nominal_height), device=self.device, dtype=torch.float32
        )

    @property
    def command(self) -> torch.Tensor:
        """The desired base command. Shape is (num_envs, 6).

        Components: [lin_vel_x, lin_vel_y, ang_vel_z, target_pitch, target_lean, target_height]
        """
        return self.vel_command_b

    def _resample_command(self, env_ids):
        # Sample base velocities via parent (this also re-rolls is_standing_env and zeroes standing envs)
        super()._resample_command(env_ids)
        # Low-speed oversampling: resample a random fraction of the NON-standing envs' lin_vel_x/y into a
        # small band so the near-zero regime is dense, not the sparse tail of the uniform range. Standing
        # envs are left at the zero the parent set.
        rel_low = getattr(self.cfg, "rel_low_speed_envs", 0.0)
        if rel_low > 0.0:
            band = getattr(self.cfg, "low_speed_max", 0.3)
            non_standing = env_ids[~self.is_standing_env[env_ids]]
            if len(non_standing) > 0:
                low_ids = non_standing[torch.rand(len(non_standing), device=self.device) < rel_low]
                if len(low_ids) > 0:
                    self.vel_command_b[low_ids, 0] = torch.empty(len(low_ids), device=self.device).uniform_(-band, band)
                    self.vel_command_b[low_ids, 1] = torch.empty(len(low_ids), device=self.device).uniform_(-band, band)
        self._sampled_xy[env_ids] = self.vel_command_b[env_ids, :2]
        # Sample pitch target
        r = torch.empty(len(env_ids), device=self.device)
        if self.cfg.ranges.ang_pos_y is not None:
            pos_range = self.cfg.ranges.ang_pos_y
            self.target_pitch[env_ids] = r.uniform_(*pos_range)
        else:
            self.target_pitch[env_ids] = 0.0
        # Sample lean target
        q = torch.empty(len(env_ids), device=self.device)
        if self.cfg.ranges.ang_pos_x is not None:
            pos_range = self.cfg.ranges.ang_pos_x
            self.target_lean[env_ids] = q.uniform_(*pos_range)
        else:
            self.target_lean[env_ids] = 0.0
        # Sample height target (metres). Standing envs get one too: see the class docstring.
        self.target_height[env_ids] = sample_target_height(
            len(env_ids), self.cfg.ranges.height, self.cfg.nominal_height, self.device
        )

        # Reset our own cmd_*/actual_* metrics here, not just at episode end. CommandManager.reset() (the
        # base framework) only zeros self.metrics on a full episode reset, not on this mid-episode resample
        # -- fine for tasks where resampling_time_range roughly matches episode_length_s, but this task's
        # episode_length_s=40s spans 4 full resampling_time_range=10s cycles, so without this, the
        # accumulator in _update_metrics (`+= value / max_command_step`, where max_command_step normalizes
        # ONE resample cycle) keeps summing across all 4 cycles before ever resetting -- inflating every
        # cmd_*/actual_* metric ~4x by episode end (observed directly: actual_height reading ~1.0-1.3
        # instead of the physically sane ~0.3). Resetting here makes each accumulation window match exactly
        # one resample cycle, whichever ends first (next resample, or episode end). error_vel_xy/error_vel_yaw
        # are the base class's own metrics, accumulated by its own code we don't control -- not touched here.
        for key in (
            "cmd_lin_vel_x", "cmd_lin_vel_y", "cmd_ang_vel_z", "cmd_pitch", "cmd_lean", "cmd_height",
            "actual_lin_vel_x", "actual_lin_vel_y", "actual_ang_vel_z", "actual_pitch", "actual_lean",
            "actual_height",
        ):
            self.metrics[key][env_ids] = 0.0


    def enable_manual_override(self):
        """Switch from automatic resampling to a fixed, externally-set command (see set_manual_command).

        Used by play.py's --manual_commands mode. _resample_command may still fire on its usual timer, but
        once manual_override is on, _update_command no longer reads anything it wrote, so it's harmless.
        """
        self.manual_override = True

    def set_manual_command(self, values: list[float]):
        """Set the exact [lin_vel_x, lin_vel_y, ang_vel_z, pitch, lean, height] command for every env.

        A 5-value list (no height) keeps the nominal stance height, so older callers still work.
        """
        values = pad_command(values, self.cfg.nominal_height)
        self.manual_command = torch.tensor(values, device=self.device, dtype=torch.float32)

    def _update_command(self):
        """Post-processes the velocity, pitch, lean and height commands."""
        if self.manual_override:
            self.vel_command_b[:] = self.manual_command
            return
        super()._update_command()
        # Zero pitch and lean for standing envs BEFORE copying them into the command buffer, so a standing env's
        # whole command (all five terms) is exactly zero on the same step. (Zeroing after the copy left a stale
        # non-zero pitch/lean for one step, which flips the hard stand-still gate off for that step.)
        standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
        self.target_pitch[standing_env_ids] = 0.0
        self.target_lean[standing_env_ids] = 0.0
        # Copy pitch, lean and height targets into the command buffer. Height is re-assigned for EVERY env,
        # standing included, because the parent just zeroed the whole row of each standing env.
        self.vel_command_b[:, 3] = self.target_pitch
        self.vel_command_b[:, 4] = self.target_lean
        self.vel_command_b[:, 5] = self.target_height
        if self.cfg.limit_off_flat:
            self._limit_off_flat()

    def _limit_off_flat(self):
        """Cap backward/sideways speed and shrink pitch/lean on non-flat tiles; the sampled command is kept, so it returns on flat ones."""
        from . import terrain_reference as tref

        off_flat = ~tref.get(self._env).on_flat(self.robot.data.root_pos_w[:, :2])
        raw = self.vel_command_b.clone()
        raw[:, :2] = self._sampled_xy
        self.vel_command_b[:] = tcm.limit_command(
            raw, off_flat, self.cfg.off_flat_max_back, self.cfg.off_flat_max_side, self.cfg.off_flat_angle_scale
        )

    def reset(self, env_ids=None):
        extras = super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.progress_commanded[ids] = 0.0
        self.progress_covered[ids] = 0.0
        return extras

    def _update_metrics(self):
        """Extends the base tracking-error metrics with the raw commanded values themselves."""
        super()._update_metrics()
        commanded, covered = tcm.progress_step(
            self.vel_command_b[:, :2], self.robot.data.root_lin_vel_b[:, :2], self._env.step_dt
        )
        self.progress_commanded += commanded
        self.progress_covered += covered
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt
        self.metrics["cmd_lin_vel_x"] += self.vel_command_b[:, 0] / max_command_step
        self.metrics["cmd_lin_vel_y"] += self.vel_command_b[:, 1] / max_command_step
        self.metrics["cmd_ang_vel_z"] += self.vel_command_b[:, 2] / max_command_step
        self.metrics["cmd_pitch"] += self.vel_command_b[:, 3] / max_command_step
        self.metrics["cmd_lean"] += self.vel_command_b[:, 4] / max_command_step
        self.metrics["cmd_height"] += self.vel_command_b[:, 5] / max_command_step
        # Achieved velocity, same base frame as vel_command_b, so directly comparable to the cmd_* values.
        self.metrics["actual_lin_vel_x"] += self.robot.data.root_lin_vel_b[:, 0] / max_command_step
        self.metrics["actual_lin_vel_y"] += self.robot.data.root_lin_vel_b[:, 1] / max_command_step
        self.metrics["actual_ang_vel_z"] += self.robot.data.root_ang_vel_b[:, 2] / max_command_step
        height, current_pitch, current_lean = self._pose_metrics()
        self.metrics["actual_height"] += height / max_command_step
        self.metrics["actual_pitch"] += current_pitch / max_command_step
        self.metrics["actual_lean"] += current_lean / max_command_step

    def _pose_metrics(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(base height, pitch, lean) as logged. World values, or measured from the ground plane under the base when
        ``cfg.ground_relative_metrics`` is set (Rough task), the same reference the ground rewards use: on a slope a
        robot lying level with it reads pitch ~0 and the height above the surface, not above z = 0."""
        pos = self.robot.data.root_pos_w
        roll, pitch, yaw = math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w)
        if not self.cfg.ground_relative_metrics:
            return pos[:, 2], pitch, roll
        from . import terrain_reference as tref
        from . import terrain_relative as tr

        z0, sx, sy, _ = tref.get(self._env).plane(self._env, pos[:, :2], yaw)
        ground_pitch, ground_roll = tr.ground_pitch_roll(sx, sy)
        return tr.height_above_plane(pos[:, 2], z0, sx, sy), pitch - ground_pitch, roll - ground_roll

    def _set_debug_vis_impl(self, debug_vis: bool):
        super()._set_debug_vis_impl(debug_vis)
        if debug_vis and self.cfg.ranges.ang_pos_y is not None:
            if not hasattr(self, "cmd_pitch_visualizer"):
                self.cmd_pitch_visualizer = VisualizationMarkers(self.cfg.cmd_pitch_visualizer_cfg)
            self.cmd_pitch_visualizer.set_visibility(True)
        if debug_vis and self.cfg.ranges.ang_pos_x is not None:
            if not hasattr(self, "cmd_lean_visualizer"):
                self.cmd_lean_visualizer = VisualizationMarkers(self.cfg.cmd_lean_visualizer_cfg)
            self.cmd_lean_visualizer.set_visibility(True)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        # This override previously shadowed the base class's own _debug_vis_callback entirely, which is
        # what updates the inherited velocity_goal/velocity_current arrows every frame -- without this,
        # those two markers were only ever posed once at construction (frozen), never following the robot
        # or the live command afterward.
        super()._debug_vis_callback(event)
        self._set_debug_vis_impl(True)

        # Commanded values come from vel_command_b (the live active command), not target_pitch/target_lean
        # -- in --manual_commands mode, _update_command's manual branch only ever writes vel_command_b, so
        # target_pitch/target_lean stay frozen at whatever they were before manual override was enabled.
        # Reading vel_command_b here keeps these arrows correct in both auto and manual modes.
        #
        # Yaw-only heading quaternion, composed into both arrows below (see _visualize_angle_arrow): pitch
        # and lean are absolute targets measured from level/flat, not an offset on top of the robot's
        # current attitude, so only yaw (which way the robot is currently facing) should be folded in --
        # composing with the robot's *full* current orientation (like isaaclab's own velocity arrows do,
        # correctly, for body-frame velocity) would double-count any existing pitch/roll disturbance here.
        # Without composing in yaw at all (the previous behavior), the arrow only ever pointed along a
        # fixed world axis regardless of which way the robot was actually facing -- confirmed directly to
        # be the reported bug ("doesn't point in the same direction as the robot's heading sometimes").
        _, _, yaw = math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w)
        zeros = torch.zeros_like(yaw)
        heading_quat = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)

        if self.cfg.ranges.ang_pos_y is not None:
            pitch_pos_w = self.robot.data.root_pos_w.clone()
            pitch_pos_w[:, 2] += 0.3
            self._visualize_angle_arrow(
                self.cmd_pitch_visualizer, pitch_pos_w, self.vel_command_b[:, 3], heading_quat, axis="pitch"
            )

        if self.cfg.ranges.ang_pos_x is not None:
            lean_pos_w = self.robot.data.root_pos_w.clone()
            lean_pos_w[:, 2] += 0.45
            self._visualize_angle_arrow(
                self.cmd_lean_visualizer, lean_pos_w, self.vel_command_b[:, 4], heading_quat, axis="lean"
            )

    def _visualize_angle_arrow(
        self,
        visualizer: VisualizationMarkers,
        pos_w: torch.Tensor,
        angle_rad: torch.Tensor,
        heading_quat: torch.Tensor,
        axis: str,
    ):
        """Poses `visualizer`'s arrow at `pos_w`, rotated by `angle_rad` about the pitch (Y) or lean/roll
        (X) axis *in the robot's current heading frame* (`heading_quat`, yaw-only), then transformed into
        world frame -- so the arrow points along wherever the robot is currently facing, tilted by
        `angle_rad`, instead of always pointing along a fixed world axis. Arrow length scales with the
        angle's magnitude."""
        if axis == "pitch":
            local_quat = math_utils.quat_from_euler_xyz(
                torch.zeros_like(angle_rad), angle_rad, torch.zeros_like(angle_rad)
            )
        else:
            local_quat = math_utils.quat_from_euler_xyz(
                angle_rad, torch.zeros_like(angle_rad), torch.zeros_like(angle_rad)
            )
        quat = math_utils.quat_mul(heading_quat, local_quat)
        scale = torch.tensor(visualizer.cfg.markers["arrow"].scale, device=self.device).repeat(len(angle_rad), 1)
        scale[:, 0] *= torch.abs(angle_rad) * 2.0 + 0.05
        scale[:, 1] *= torch.abs(angle_rad) * 2.0 + 0.05
        scale[:, 2] *= 0.1
        visualizer.visualize(pos_w, quat, scale)


# Step 2: Now the config can reference the already-defined command class
@configclass
class UniformVelocityCommandCfgWithPitch(_UVCCfg):
    """Configuration for the uniform velocity command generator with pitch and lean.

    The command comprises of:
    - Linear velocity in x and y direction (m/s)
    - Angular velocity around z-axis (rad/s)
    - Target pitch angle (rad)
    - Target lean angle (rad)
    - Target base height (m)

    The robot should lean forward/backward while walking toward the sampled pitch angle.

    Height is commanded and rewarded against simulator ground truth but never observed as an ACTUAL value --
    see UniformVelocityCommandWithPitch's class docstring.
    """

    class_type: ClassVar = UniformVelocityCommandWithPitch

    rel_low_speed_envs: float = 0.0
    """Fraction of the NON-standing envs whose lin_vel_x/lin_vel_y are resampled into a small low-speed band
    on each resample. The uniform (-1,1) range makes near-zero speeds a thin tail, yet standing and slow
    walking are distinct skills (the robot fell at low commanded speeds), so this practices them densely.
    0 disables it (plain uniform). Independent of rel_standing_envs, which zeroes the command entirely."""

    low_speed_max: float = 0.3
    """Half-width (m/s) of the low-speed band when rel_low_speed_envs > 0: lin_vel_x and lin_vel_y are each
    resampled ~ U(-low_speed_max, low_speed_max) for the selected envs."""

    ground_relative_metrics: bool = False
    """Log actual_height / actual_pitch / actual_lean relative to the ground plane under the base instead of the world
    frame (Rough task; the flat task keeps world values, which are the same there)."""

    limit_off_flat: bool = False
    """Rough task, training: on non-flat tiles cap backward and sideways speed (``off_flat_max_back``, ``off_flat_max_side``)
    and scale pitch/lean by ``off_flat_angle_scale``. The sampled command is kept; manual commands are never limited."""
    off_flat_max_back: float = 0.3
    off_flat_max_side: float = 0.3
    off_flat_angle_scale: float = 0.3

    nominal_height: float = 0.337
    """The default-stance base height (m). Used as the height command when `ranges.height` is None, as the initial
    value of the command buffer, and as the height filled in for a manual command given without one. 0.337 is the
    height the default joint pose produces."""

    @configclass
    class Ranges:
        """Extended uniform distribution ranges for velocity and pitch commands."""

        lin_vel_x: tuple[float, float] = MISSING
        """Range for the linear-x velocity command (in m/s)."""

        lin_vel_y: tuple[float, float] = MISSING
        """Range for the linear-y velocity command (in m/s)."""

        ang_vel_z: tuple[float, float] = MISSING
        """Range for the angular-z velocity command (in rad/s)."""

        heading: tuple[float, float] | None = None
        """Range for the heading command (in rad)."""

        ang_pos_y: tuple[float, float] | None = None
        """Range for the target pitch angle (in rad). Defaults to None. """

        ang_pos_x: tuple[float, float] | None = None
        """Range for the target lean angle (in rad). Defaults to None. """

        height: tuple[float, float] | None = None
        """Range for the target base height (in m). None keeps every env at `nominal_height` (no height command
        variation). Keep the upper end well below fully-extended legs (~0.40 m for a Go2: thigh and calf are each
        ~0.21 m), where the knee is kinematically singular."""

    ranges: Ranges = Ranges()  # type: ignore

    # Commanded pitch/lean arrows only (no actual-value counterparts -- deliberately dropped to cut visual
    # clutter). .replace() is a plain shallow dataclasses.replace() (confirmed in isaaclab.utils.configclass)
    # -- it does NOT copy the nested `markers` dict, so every one of these deepcopies it before mutating
    # scale/color, or they'd end up sharing (and stomping) the same underlying "arrow" marker object.
    cmd_pitch_visualizer_cfg: VisualizationMarkersCfg = RED_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/pitch_cmd"
    )
    """Commanded pitch arrow (red)."""
    cmd_pitch_visualizer_cfg.markers = {"arrow": copy.deepcopy(cmd_pitch_visualizer_cfg.markers["arrow"])}
    cmd_pitch_visualizer_cfg.markers["arrow"].scale = (0.4, 0.4, 0.4)

    cmd_lean_visualizer_cfg: VisualizationMarkersCfg = RED_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/lean_cmd"
    )
    """Commanded lean arrow (purple)."""
    cmd_lean_visualizer_cfg.markers = {"arrow": copy.deepcopy(cmd_lean_visualizer_cfg.markers["arrow"])}
    cmd_lean_visualizer_cfg.markers["arrow"].visual_material.diffuse_color = (0.6, 0.0, 1.0)
    cmd_lean_visualizer_cfg.markers["arrow"].scale = (0.4, 0.4, 0.4)

    goal_vel_visualizer_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_goal"
    )
    """The configuration for the goal velocity visualization marker."""
    goal_vel_visualizer_cfg.markers = {"arrow": copy.deepcopy(goal_vel_visualizer_cfg.markers["arrow"])}
    # Base class default is (0.5, 0.5, 0.5) (isaaclab's UniformVelocityCommandCfg); halved again here per
    # explicit request to shrink the commanded/current velocity arrows by half from their current size.
    goal_vel_visualizer_cfg.markers["arrow"].scale = (0.2, 0.2, 0.2)

    current_vel_visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_current"
    )
    """The configuration for the current velocity visualization marker."""
    # Overridden here (base class leaves this at its own default of BLUE_ARROW_X_MARKER_CFG, scale
    # (0.5, 0.5, 0.5)) purely to halve its size to match goal_vel_visualizer_cfg above -- same deepcopy
    # requirement as the other two visualizers, to avoid mutating the shared BLUE_ARROW_X_MARKER_CFG.
    current_vel_visualizer_cfg.markers = {"arrow": copy.deepcopy(current_vel_visualizer_cfg.markers["arrow"])}
    current_vel_visualizer_cfg.markers["arrow"].scale = (0.25, 0.25, 0.25)


def get_pitch_command(env, command_name: str) -> torch.Tensor:
    """Get the target pitch command from the command manager.

    Args:
        env: The environment.
        command_name: The name of the command to query.

    Returns:
        The target pitch command tensor of shape (num_envs,).
    """
    cmd = env.command_manager.get_command(command_name)
    return cmd[:, 3]

def get_lean_command(env, command_name: str) -> torch.Tensor:
    """Get the target lean command from the command manager.

    Args:
        env: The environment.
        command_name: The name of the command to query.

    Returns:
        The target lean command tensor of shape (num_envs,).
    """
    cmd = env.command_manager.get_command(command_name)
    return cmd[:, 4]
