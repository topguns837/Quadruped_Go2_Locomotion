# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The blind locomotion task on the ``terrain.yaml`` grid: ``Quadruped-Locomotion-Go2-Rough`` (+ ``-Play``).

Same robot, observations, rewards and events as ``Quadruped-Locomotion-Go2``; only the ground differs. The terrain file is
read when the env is built (``RoughEnv``), after Hydra overrides, so a profile can point ``env.terrain_config`` at its own copy.
The flat task and its profiles are untouched.
"""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import mdp

from .env_cfg import QuadrupedLocomotionEnvCfg, QuadrupedLocomotionEnvCfg_PLAY
from .terrains import terrain_cfg
from .terrains import terrain_config as tc


FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
STUMBLE_WEIGHT = -3.0
EDGE_WEIGHT = -2.0
THIGH_CONTACT_WEIGHT = -3.0
EDGE_MIN_LEVEL = 4
CONTACT_HISTORY = 4
"""Physics steps the foot contact sensor keeps: all four of a control step, so a one-step toe strike is seen."""


def apply_ground_rewards(env_cfg):
    """Switch the Rough task's reward terms to the ground-relative versions and add the stumble and edge terms.

    Idempotent (it runs again after Hydra overrides): swapped terms keep whatever weight a profile gave them, and a new
    term or the thigh weight is only set the first time.
    """
    r = env_cfg.rewards
    r.height_penalty.func = mdp.base_height_ground
    r.track_pitch_exp.func = mdp.track_pitch_ground
    r.track_lean_exp.func = mdp.track_lean_ground
    r.lin_vel_z_l2.func = mdp.lin_vel_z_ground
    r.foot_lift.params["ground_relative"] = True
    r.foot_swing_clearance.params["ground_relative"] = True
    names = r.undesired_contacts.params["sensor_cfg"].body_names
    if ".*thigh" not in names:
        r.undesired_contacts.params["sensor_cfg"].body_names = [*names, ".*thigh"]
        r.undesired_contacts.weight = THIGH_CONTACT_WEIGHT
    if getattr(r, "foot_stumble", None) is None:
        r.foot_stumble = RewTerm(
            func=mdp.foot_stumble, weight=STUMBLE_WEIGHT,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)},
        )
        r.foot_edge = RewTerm(
            func=mdp.foot_edge, weight=EDGE_WEIGHT,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET),
                "min_level": EDGE_MIN_LEVEL,
            },
        )
    if getattr(env_cfg.terminations, "foot_stuck", None) is None:
        # A foot wedged in a gap for ~1 s and a sideways topple (a hip or thigh on the ground with the body tilted) both count as a fall
        # (-750 via is_terminated)
        env_cfg.terminations.foot_stuck = DoneTerm(  # USER: thresholds are first guesses, tune from the logs / A/B
            func=mdp.foot_stuck,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET),
                # every tunable is listed so a profile can override it (Hydra only changes keys that exist)
                "depth_below_m": 0.05, "max_foot_speed": 0.1, "min_command": 0.1, "grace_steps": 50, "terminate": True,
            },
        )
        env_cfg.terminations.toppled = DoneTerm(
            func=mdp.toppled,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*hip", ".*thigh"]),
                "tilt_cos": -0.5, "force_threshold": 1.0,
            },
        )
    env_cfg.scene.contact_forces.history_length = CONTACT_HISTORY
    env_cfg.commands.base_velocity.ground_relative_metrics = True
    if getattr(env_cfg.observations, "terrain", None) is None:
        env_cfg.observations.terrain = TerrainObsCfg()
    return env_cfg


@configclass
class TerrainObsCfg(ObsGroup):
    """Critic-only terrain group: 187 heightmap values, 4 foot contacts, 4 foot clearances. The critic reads it only when a
    profile lists it (``agent.obs_groups.critic: [critic, terrain]``); the actor never does."""

    heightmap = ObsTerm(func=mdp.terrain_heightmap, params={"show_markers": False})
    foot_contact = ObsTerm(func=mdp.foot_contacts, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
    foot_clearance = ObsTerm(func=mdp.foot_clearances, params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET)})

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


SPAWN_MARGIN_M = 0.35
"""Distance (m) kept between the spawn range and the pad edge, so the feet never start inside a slope."""


def finalize_terrain(env_cfg):
    """Build the terrain grid from ``env_cfg.terrain_config``. Idempotent; returns ``env_cfg``.

    With ``terrain_curriculum`` (training) robots start on rows 0..``start_row`` and ``terrain_levels_progress`` moves them;
    otherwise they start on any row. The flat task's ``terrain_levels_vel`` term, which only knows the old grid, is replaced.
    """
    if env_cfg.terrain_config is None:  # the caller supplies its own terrain (tests building a wall, say)
        return env_cfg
    mix = tc.load(env_cfg.terrain_config)
    env_cfg.scene.terrain.terrain_generator = terrain_cfg.make_generator_cfg(mix, seed=env_cfg.terrain_seed)
    if env_cfg.terrain_curriculum and mix.level_curriculum:
        env_cfg.scene.terrain.max_init_terrain_level = mix.start_row
        env_cfg.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels_progress)
        # Off-flat command limits exist (commands.limit_off_flat) but are off for now: full command range on every tile
    else:
        env_cfg.scene.terrain.max_init_terrain_level = None
        env_cfg.curriculum.terrain_levels = None
    # Robots start inside the flat pad with the footprint (about 0.35 m from the base centre) still on it
    half = max(mix.pad_m / 2 - SPAWN_MARGIN_M, 0.0)
    env_cfg.events.reset_base.params["pose_range"].update(x=(-half, half), y=(-half, half))
    apply_ground_rewards(env_cfg)
    print("[INFO] " + tc.summary(mix).replace("\n", "\n[INFO] "))
    return env_cfg


@configclass
class QuadrupedLocomotionRoughEnvCfg(QuadrupedLocomotionEnvCfg):
    terrain_config: str | None = tc.DEFAULT_PATH
    """Terrain file (``terrains/terrain.yaml`` by default): which types, their shares, difficulty slices and limits.
    None leaves ``scene.terrain`` exactly as the caller set it."""
    terrain_curriculum: bool = True
    """Training: robots move between rows by progress and off-flat commands are limited (``terrain.yaml`` ``curriculum:``)."""
    terrain_seed: int | None = None
    """Seed of the terrain layout; None follows the global seed."""

    def __post_init__(self):
        super().__post_init__()
        finalize_terrain(self)


@configclass
class QuadrupedLocomotionRoughEnvCfg_PLAY(QuadrupedLocomotionEnvCfg_PLAY):
    terrain_config: str | None = tc.DEFAULT_PATH
    terrain_curriculum: bool = False
    terrain_seed: int | None = None

    def __post_init__(self):
        super().__post_init__()
        finalize_terrain(self)


class RoughEnv(ManagerBasedRLEnv):
    """``ManagerBasedRLEnv`` that builds its terrain from the final (post-override) ``terrain_config``."""

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(finalize_terrain(cfg), render_mode=render_mode, **kwargs)
