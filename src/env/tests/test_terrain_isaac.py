# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The terrain.yaml grid inside Isaac Lab: the generator builds it, the meshes carry the shapes, the Rough task runs on it.

Needs Isaac Sim and a GPU:  RUN_ISAAC_TESTS=1 <isaac python> -m pytest src/env/tests/test_terrain_isaac.py
"""

import os

import pytest

if os.environ.get("RUN_ISAAC_TESTS") != "1":
    pytest.skip("needs Isaac Sim (set RUN_ISAAC_TESTS=1)", allow_module_level=True)

from isaaclab.app import AppLauncher

_app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.terrains import TerrainGenerator  # noqa: E402

import quadruped_go2_locomotion  # noqa: E402, F401
from quadruped_go2_locomotion import rough_env_cfg as rc  # noqa: E402
from quadruped_go2_locomotion.terrains import terrain_cfg as tcfg  # noqa: E402
from quadruped_go2_locomotion.terrains import terrain_config as tc  # noqa: E402

TASK = "Quadruped-Locomotion-Go2-Rough"


@pytest.fixture(scope="module")
def generated():
    mix = tc.load(tc.DEFAULT_PATH)
    cfg = tcfg.make_generator_cfg(mix, seed=0)
    cfg.border_width = 1.0  # a small apron: the test only looks at the grid
    return mix, TerrainGenerator(cfg, device="cpu")


@pytest.mark.parametrize("task", [TASK, TASK + "-Play"])
def test_the_tasks_are_registered(task):
    assert task in gym.registry


def test_the_grid_is_rows_by_columns_with_one_origin_per_tile(generated):
    mix, gen = generated
    assert gen.terrain_origins.shape == (mix.rows, len(mix.columns), 3)


def test_every_spawn_origin_is_on_flat_ground_at_zero(generated):
    _, gen = generated
    np.testing.assert_allclose(gen.terrain_origins[..., 2], 0.0, atol=1e-6)


def test_the_smaller_pad_is_used_features_start_inside_the_old_two_metre_square(generated):
    """With tile.pad_m 1.2 the hardest steps start 60 cm from the centre; Isaac's own 2 m spawn window would have missed that."""
    mix, gen = generated
    assert mix.pad_m == 1.2
    col = next(i for i, c in enumerate(mix.columns) if c.shape == "steps")
    ox, oy, _ = gen.terrain_origins[mix.rows - 1, col]
    verts = gen.terrain_mesh.vertices
    ring = np.maximum(np.abs(verts[:, 0] - ox), np.abs(verts[:, 1] - oy))
    inside = (ring > 0.62) & (ring < 0.98)
    assert float(np.max(np.abs(verts[inside, 2]))) > 0.02
    near_pad = ring <= 0.58
    assert float(np.max(np.abs(verts[near_pad, 2]))) < 1e-6


def test_the_meshes_carry_steps_hills_and_gaps(generated):
    _, gen = generated
    z = gen.terrain_mesh.vertices[:, 2]
    assert z.max() > 0.40  # steps and slopes at the hard rows
    assert z.min() < -0.25  # the deepest gaps


def test_each_column_is_its_own_terrain_type(generated):
    """Hardest row: the steps columns hold risers, the flat columns are flat, in the tile around their origin."""
    mix, gen = generated
    size = mix.size_m
    verts = gen.terrain_mesh.vertices
    hardest = mix.rows - 1
    for col, c in enumerate(mix.columns):
        ox, oy, _ = gen.terrain_origins[hardest, col]
        near = (np.abs(verts[:, 0] - ox) < size / 2 - 0.1) & (np.abs(verts[:, 1] - oy) < size / 2 - 0.1)
        span = np.ptp(verts[near, 2])
        if c.shape == "flat":
            assert span < 1e-6, col
        if c.shape in ("steps", "smooth_slope", "gaps"):
            assert span > 0.05, (col, c.shape)


def test_the_rough_task_builds_steps_and_resets_on_the_grid():
    cfg = rc.QuadrupedLocomotionRoughEnvCfg_PLAY()
    cfg.scene.num_envs = 8
    env = gym.make(TASK + "-Play", cfg=cfg)
    obs, _ = env.reset()
    u = env.unwrapped
    zero = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)
    for _ in range(25):
        obs, *_ = env.step(zero)
    assert torch.isfinite(obs["policy"]).all()
    height = u.scene["robot"].data.root_pos_w[:, 2] - u.scene.env_origins[:, 2]
    assert bool((height > 0.2).all() and (height < 0.6).all())  # standing on its pad, not in the ground and not falling
    env.close()
