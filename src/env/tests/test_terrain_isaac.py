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


@pytest.fixture(scope="module")
def rough_env():
    """One Rough env for every test that needs the simulator (a second env in the same process hangs Kit)."""
    cfg = rc.QuadrupedLocomotionRoughEnvCfg()
    cfg.scene.num_envs = 16
    env = gym.make(TASK, cfg=cfg)
    env.reset()
    u = env.unwrapped
    zero = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)
    for _ in range(30):
        env.step(zero)
    yield env, zero
    env.close()


def test_the_rough_task_builds_steps_and_resets_on_the_grid(rough_env):
    env, zero = rough_env
    u = env.unwrapped
    obs, *_ = env.step(zero)
    assert torch.isfinite(obs["policy"]).all()
    height = u.scene["robot"].data.root_pos_w[:, 2] - u.scene.env_origins[:, 2]
    assert bool((height > 0.2).all() and (height < 0.6).all())  # standing on its pad, not in the ground and not falling


def test_the_spawn_range_keeps_the_feet_on_the_pad():
    cfg = rc.QuadrupedLocomotionRoughEnvCfg()
    mix = tc.load(tc.DEFAULT_PATH)
    pose = cfg.events.reset_base.params["pose_range"]
    half = mix.pad_m / 2 - rc.SPAWN_MARGIN_M
    assert pose["x"] == (-half, half) and pose["y"] == (-half, half)
    assert half >= 0.0 and half + 0.35 <= mix.pad_m / 2 + 1e-9


def test_the_height_map_matches_the_mesh_and_the_spawn_pads(rough_env):
    from quadruped_go2_locomotion.mdp import terrain_reference as ref_mod
    from quadruped_go2_locomotion.mdp import terrain_relative as tr

    u = rough_env[0].unwrapped
    ref = ref_mod.get(u)
    origins = u.scene.terrain.terrain_origins  # (rows, cols, 3)
    pts = origins[..., :2].reshape(1, -1, 2)
    z = tr.lookup_height(ref.ground, ref.origin, ref_mod.RES, pts)[0]
    # the tile's spawn point is on its pad: the table agrees with the generator's own origin height
    assert torch.allclose(z, origins[..., 2].reshape(-1), atol=0.06)
    # tile lookup agrees with the origins grid
    r, c = ref.tile_index(origins[..., :2].reshape(-1, 2))
    assert (r == torch.arange(ref.rows, device=r.device).repeat_interleave(ref.cols)).all()
    assert (c == torch.arange(ref.cols, device=c.device).repeat(ref.rows)).all()
    # gaps are filled in the surface, edges only exist on the edge types, the pad has none
    assert ref.surface.min() >= ref.ground.min() and float(ref.ground.min()) < -0.05
    assert bool(ref.edge.any())
    assert not bool(tr.lookup_height(ref.edge.float(), ref.origin, ref_mod.RES, pts).any())
    assert float(ref.ground.max()) < 1.5


def test_ground_rewards_equal_the_flat_ones_on_flat_tiles_and_stay_silent_on_the_pad(rough_env):
    from quadruped_go2_locomotion.mdp import rewards as rw
    from quadruped_go2_locomotion.mdp import terrain_reference as ref_mod
    from quadruped_go2_locomotion.mdp import terrain_rewards as tw

    env, zero = rough_env
    u = env.unwrapped
    assert u.scene.sensors["contact_forces"].data.net_forces_w_history.shape[1] == rc.CONTACT_HISTORY
    ref = ref_mod.get(u)
    flat = ref.on_flat(u.scene["robot"].data.root_pos_w[:, :2])
    params = u.reward_manager.get_term_cfg("height_penalty").params
    old = rw.base_height_l1_pitch(u, **params)
    new = tw.base_height_ground(u, **params)
    assert torch.isfinite(new).all()
    if flat.any():
        assert torch.allclose(old[flat], new[flat], atol=2e-3)
    for name in ("track_pitch_exp", "track_lean_exp", "foot_stumble", "foot_edge", "undesired_contacts"):
        term = u.reward_manager.get_term_cfg(name)
        assert torch.isfinite(term.func(u, **term.params)).all(), name
    # robots standing on their pad: no stumble, no edge
    assert float(u.reward_manager.get_term_cfg("foot_stumble").func(u, **u.reward_manager.get_term_cfg("foot_stumble").params).sum()) == 0.0
    assert float(u.reward_manager.get_term_cfg("foot_edge").func(u, **u.reward_manager.get_term_cfg("foot_edge").params).sum()) == 0.0
    # the full step has finite rewards
    _, rew, *_ = env.step(zero)
    assert torch.isfinite(rew).all()


def test_levels_move_by_progress_and_survive_save_and_restore(rough_env):
    from quadruped_go2_locomotion.mdp import curriculums

    env, _ = rough_env
    u = env.unwrapped
    terrain = u.scene.terrain
    cmd = u.command_manager.get_term("base_velocity")
    assert int(terrain.terrain_levels.max()) <= tc.load(tc.DEFAULT_PATH).start_row
    ids = torch.arange(u.num_envs, device=u.device)
    before = terrain.terrain_levels.clone()
    cmd.progress_commanded[:] = 10.0
    cmd.progress_covered[:] = 9.5  # every robot walked its command: all move up
    state = curriculums.terrain_levels_progress(u, ids)
    assert "mean" in state and "flat" in state
    assert bool((terrain.terrain_levels >= before).all()) and bool((terrain.terrain_levels > before).any())
    saved = curriculums.get_curriculum_state(u)
    cmd.progress_covered[:] = 0.0  # none walked: all move down
    curriculums.terrain_levels_progress(u, ids)
    assert bool((terrain.terrain_levels <= saved["terrain_levels"].to(u.device)).all())
    curriculums.set_curriculum_state(u, saved)
    assert torch.equal(terrain.terrain_levels, saved["terrain_levels"].to(u.device))


def test_commands_are_not_limited_off_flat_by_default(rough_env):
    env, zero = rough_env
    u = env.unwrapped
    cmd = u.command_manager.get_term("base_velocity")
    assert not cmd.cfg.limit_off_flat
    cmd._sampled_xy[:] = torch.tensor([-1.0, 0.9], device=u.device)
    cmd.vel_command_b[:, :2] = cmd._sampled_xy
    env.step(zero)
    assert torch.allclose(cmd.command[:, :2], cmd._sampled_xy)  # the sampled command passes through untouched
