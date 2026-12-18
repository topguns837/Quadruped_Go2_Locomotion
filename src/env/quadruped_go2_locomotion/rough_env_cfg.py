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
from isaaclab.utils import configclass

from .env_cfg import QuadrupedLocomotionEnvCfg, QuadrupedLocomotionEnvCfg_PLAY
from .terrains import terrain_cfg
from .terrains import terrain_config as tc


def finalize_terrain(env_cfg):
    """Build the terrain grid from ``env_cfg.terrain_config``. Idempotent; returns ``env_cfg``.

    Robots start on any row and column (the level curriculum for this task comes with its own term), and the flat task's
    ``terrain_levels_vel`` term, which only knows the old grid, is removed.
    """
    if env_cfg.terrain_config is None:  # the caller supplies its own terrain (tests building a wall, say)
        return env_cfg
    mix = tc.load(env_cfg.terrain_config)
    env_cfg.scene.terrain.terrain_generator = terrain_cfg.make_generator_cfg(mix, seed=env_cfg.terrain_seed)
    env_cfg.scene.terrain.max_init_terrain_level = None
    env_cfg.curriculum.terrain_levels = None
    print("[INFO] " + tc.summary(mix).replace("\n", "\n[INFO] "))
    return env_cfg


@configclass
class QuadrupedLocomotionRoughEnvCfg(QuadrupedLocomotionEnvCfg):
    terrain_config: str | None = tc.DEFAULT_PATH
    """Terrain file (``terrains/terrain.yaml`` by default): which types, their shares, difficulty slices and limits.
    None leaves ``scene.terrain`` exactly as the caller set it."""
    terrain_seed: int | None = None
    """Seed of the terrain layout; None follows the global seed."""

    def __post_init__(self):
        super().__post_init__()
        finalize_terrain(self)


@configclass
class QuadrupedLocomotionRoughEnvCfg_PLAY(QuadrupedLocomotionEnvCfg_PLAY):
    terrain_config: str | None = tc.DEFAULT_PATH
    terrain_seed: int | None = None

    def __post_init__(self):
        super().__post_init__()
        finalize_terrain(self)


class RoughEnv(ManagerBasedRLEnv):
    """``ManagerBasedRLEnv`` that builds its terrain from the final (post-override) ``terrain_config``."""

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(finalize_terrain(cfg), render_mode=render_mode, **kwargs)
