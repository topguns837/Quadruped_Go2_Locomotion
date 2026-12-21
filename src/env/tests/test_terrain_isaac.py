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
    u = rough_env[0].unwrapped
    cmd = u.command_manager.get_term("base_velocity")
    assert not cmd.cfg.limit_off_flat  # the limits exist (commands._limit_off_flat) but are switched off
    assert cmd.cfg.ranges.lin_vel_x[0] <= -1.0  # full backward range on every tile


def test_the_terrain_group_is_195_wide_and_the_actor_input_is_unchanged(rough_env):
    u = rough_env[0].unwrapped
    dims = u.observation_manager.group_obs_dim
    assert dims["terrain"][0] == 187 + 4 + 4
    assert dims["policy"][0] == 288 and dims["critic"][0] == 306


def test_feet_standing_on_the_pad_touch_with_zero_clearance(rough_env):
    from quadruped_go2_locomotion.mdp import terrain_observations as to

    env, zero = rough_env
    u = env.unwrapped
    for _ in range(10):
        env.step(zero)
    from isaaclab.managers import SceneEntityCfg

    feet = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    sensor = SceneEntityCfg("contact_forces", body_names=feet)
    sensor.resolve(u.scene)
    asset = SceneEntityCfg("robot", body_names=feet)
    asset.resolve(u.scene)
    contacts = to.foot_contacts(u, sensor)
    clearance = to.foot_clearances(u, asset)
    assert contacts.shape == (u.num_envs, 4) and clearance.shape == (u.num_envs, 4)
    assert float(contacts.mean()) > 0.6  # standing: most feet carry load
    assert float(clearance[contacts > 0].abs().max()) < 0.5  # under 10 cm of sole height while touching


def test_the_heightmap_matches_rays_shot_at_the_real_mesh(rough_env):
    from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

    from quadruped_go2_locomotion.mdp import terrain_observations as to
    from quadruped_go2_locomotion.mdp import terrain_reference as ref_mod
    from quadruped_go2_locomotion.mdp import terrain_relative as tr

    env, zero = rough_env
    u = env.unwrapped
    ref = ref_mod.get(u)
    robot = u.scene["robot"]
    # put one robot on a high row of each of 16 different columns, so the window sees real features
    origins = u.scene.terrain.terrain_origins
    cols = torch.linspace(0, ref.cols - 1, u.num_envs, device=u.device).round().long()
    pose = robot.data.root_state_w[:, :7].clone()
    pose[:, :3] = origins[ref.rows - 2, cols]
    pose[:, 2] += 0.45
    robot.write_root_pose_to_sim(pose)
    env.step(zero)
    values = to.terrain_heightmap(u)
    assert values.shape == (u.num_envs, 187) and torch.isfinite(values).all()
    # the same window by ray casting the mesh
    points, faces = ref_mod._terrain_mesh(u.scene.terrain.terrain_prim_paths[0])
    wp_mesh = convert_to_warp_mesh(points, faces.reshape(-1), device=u.device)
    import isaaclab.utils.math as math_utils

    yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)[2]
    pts = tr.rotate_offsets(ref.hm_offsets, yaw) + robot.data.root_pos_w[:, None, :2]
    starts = torch.cat([pts, torch.full_like(pts[..., :1], float(points[:, 2].max()) + 5.0)], dim=-1).reshape(-1, 3)
    dirs = torch.zeros_like(starts)
    dirs[:, 2] = -1.0
    hit = raycast_mesh(starts, dirs, wp_mesh)[0][:, 2].reshape(u.num_envs, -1)
    ground = torch.where(torch.isfinite(hit), hit, torch.zeros_like(hit))
    expected = tr.heightmap_values(ground, robot.data.root_pos_w[:, 2])
    close = (values - expected).abs() < 0.075  # 1.5 cm of ground, scaled by 5
    assert float(close.float().mean()) > 0.97, float(close.float().mean())
    assert float(values.abs().max()) > 0.5  # the windows really contain features


def test_the_heightmap_markers_draw_without_changing_the_values(rough_env):
    from quadruped_go2_locomotion.mdp import terrain_observations as to

    u = rough_env[0].unwrapped
    plain = to.terrain_heightmap(u)
    drawn = to.terrain_heightmap(u, show_markers=True)
    assert torch.equal(plain, drawn)
    assert hasattr(u, "_heightmap_markers")


def test_foot_positions_from_link_poses_equal_isaac_labs_com_poses(rough_env):
    """mdp/foot_pose.py skips the per-step get_coms read; it must give the same world position, also after resets."""
    from quadruped_go2_locomotion.mdp import foot_pose

    env, zero = rough_env
    u = env.unwrapped
    asset = u.scene["robot"]
    ids = asset.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"])[0]
    worst = 0.0
    for step in range(40):
        env.step(zero + 0.5 * torch.randn_like(zero))
        if step % 8 == 7:
            u._reset_idx(torch.arange(0, u.num_envs, 3, device=u.device))
        ref = asset.data.body_com_pose_w[:, ids, :3]
        worst = max(worst, float((foot_pose.body_com_pos_w(asset, ids) - ref).abs().max()))
    assert worst < 1e-4
    # the foot COM offsets never move (only the base COM is randomised), so the cached ones stay valid
    live = asset.data.body_com_pos_b[:, ids]
    assert torch.allclose(foot_pose.com_offsets_b(asset, ids), live, atol=1e-6)


def test_logged_pose_metrics_are_ground_relative_on_the_rough_task_only(rough_env):
    """actual_height/pitch/lean are measured from the ground plane on Rough; the flat task keeps world values."""
    from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz
    from quadruped_go2_locomotion.mdp import terrain_reference as ref_mod
    from quadruped_go2_locomotion.mdp import terrain_relative as tr
    from quadruped_go2_locomotion.env_cfg import QuadrupedLocomotionEnvCfg

    assert QuadrupedLocomotionEnvCfg().commands.base_velocity.ground_relative_metrics is False
    env, zero = rough_env
    u = env.unwrapped
    term = u.command_manager.get_term("base_velocity")
    assert term.cfg.ground_relative_metrics is True
    robot = u.scene["robot"]
    ref = ref_mod.get(u)
    # standing on the spawn pad (flat): relative and world values agree
    env.step(zero)
    h, p, _ = term._pose_metrics()
    world_p = euler_xyz_from_quat(robot.data.root_quat_w)[1]
    assert torch.allclose(h, robot.data.root_pos_w[:, 2] - ref.plane(u, robot.data.root_pos_w[:, :2], torch.zeros_like(h))[0], atol=1e-4)
    assert float((p - world_p).abs().max()) < 0.05
    # a robot lying level with a slope: world pitch is the slope, ground-relative pitch ~ 0
    mix = tc.load(tc.DEFAULT_PATH)
    col = next(i for i, c in enumerate(mix.columns) if c.shape == "smooth_slope")
    ox, oy, _ = u.scene.terrain.terrain_origins[mix.rows - 1, col].tolist()
    cand = torch.tensor([[ox + dx, oy + dy] for dx in np.arange(-3.5, 3.6, 0.5) for dy in (-2.0, 0.0, 2.0)], device=u.device)
    xy = torch.zeros(u.num_envs, 2, device=u.device)
    best, best_pitch = None, 0.0
    for k in range(0, cand.shape[0], u.num_envs):
        chunk = cand[k : k + u.num_envs]
        xy[: chunk.shape[0]] = chunk
        ref._plane_step = -1
        z0, sx, sy, _ = ref.plane(u, xy, torch.zeros(u.num_envs, device=u.device))
        gp, _ = tr.ground_pitch_roll(sx, sy)
        for i in range(chunk.shape[0]):
            if abs(float(gp[i])) > abs(best_pitch):
                best, best_pitch = (chunk[i].clone(), float(z0[i])), float(gp[i])
    assert abs(best_pitch) > 0.1, "no slope found on the hardest smooth_slope tile"
    pose = robot.data.root_state_w[:, :7].clone()
    pose[:, :2] = best[0]
    pose[:, 2] = best[1] + 0.337
    pose[:, 3:7] = quat_from_euler_xyz(torch.zeros(1, device=u.device), torch.tensor([best_pitch], device=u.device), torch.zeros(1, device=u.device))
    robot.write_root_pose_to_sim(pose)
    ref._plane_step = -1
    h, p, _ = term._pose_metrics()
    world_p = euler_xyz_from_quat(robot.data.root_quat_w)[1]
    assert abs(float(world_p[0])) > 0.1
    assert abs(float(p[0])) < 0.05 and abs(float(h[0]) - 0.337) < 0.05
