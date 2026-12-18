# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The live camera feed: the wrapper publishes the selected robot's real camera image, and follows the dropdown.

One backend per process, because Kit starts once:

    RUN_ISAAC_TESTS=1 CAMERA_BACKEND=raycast <isaac python> -m pytest src/env/tests/test_camera_feed_isaac.py
    RUN_ISAAC_TESTS=1 CAMERA_BACKEND=rtx     <isaac python> -m pytest src/env/tests/test_camera_feed_isaac.py
"""

import math
import os
import sys
import tempfile

import pytest

if os.environ.get("RUN_ISAAC_TESTS") != "1":
    pytest.skip("needs Isaac Sim (set RUN_ISAAC_TESTS=1)", allow_module_level=True)

from isaaclab.app import AppLauncher

BACKEND = os.environ.get("CAMERA_BACKEND", "raycast")
_app = AppLauncher(headless=True, enable_cameras=BACKEND == "rtx").app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import quadruped_go2_locomotion  # noqa: E402, F401
from quadruped_go2_locomotion import vision_env_cfg as ve  # noqa: E402
from quadruped_go2_locomotion.terrains import terrain_config as _tc  # noqa: E402

FLAT_TERRAIN = _tc.DEFAULT_PATH.replace("terrain.yaml", "flat.yaml")
from quadruped_go2_locomotion.camera_feed_wrapper import CameraFeedWrapper  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "common")))
import camera_feed as cf  # noqa: E402

NUM_ENVS = 4


@pytest.fixture(scope="module")
def feed_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture(scope="module")
def env(feed_dir):
    cfg = ve.QuadrupedLocomotionVisionEnvCfg_PLAY()
    cfg.terrain_config = FLAT_TERRAIN  # geometry checks need a plane
    cfg.depth.backend = BACKEND
    cfg.depth.show_rgb = BACKEND == "rtx"
    cfg.scene.num_envs = NUM_ENVS
    e = CameraFeedWrapper(gym.make("Quadruped-Locomotion-Go2-Rough-Vision-Play", cfg=cfg), feed_dir, hz=0.0, raw=True)
    e.reset()
    yield e
    e.close()


def step(env, n=1):
    zero = torch.zeros(env.unwrapped.num_envs, env.unwrapped.action_manager.total_action_dim, device=env.unwrapped.device)
    for _ in range(n):
        env.step(zero)
    if BACKEND == "rtx":
        for _ in range(4):
            env.unwrapped.sim.render()
        env.unwrapped.scene["depth_camera"].update(env.unwrapped.step_dt, force_recompute=True)


def camera_depth(env, index):
    image = env.unwrapped.scene["depth_camera"].data.output["distance_to_image_plane"][index, ..., 0]
    return image.detach().cpu().numpy().astype(np.float32)


def test_meta_describes_the_run(env, feed_dir):
    meta = cf.read_meta(feed_dir)
    assert meta["num_envs"] == NUM_ENVS
    assert meta["backend"] == BACKEND
    assert (meta["near"], meta["far"]) == (env.unwrapped.cfg.depth.range.near, env.unwrapped.cfg.depth.range.far)


def test_the_frame_is_the_cameras_image_of_env_0(env, feed_dir):
    step(env)
    frame = cf.read_frame(feed_dir)
    assert frame["env"] == 0
    depth = cf.frame_arrays(frame)[0]
    live = camera_depth(env, 0)
    assert depth.shape == live.shape == (60, 106)
    both = np.isfinite(depth) & np.isfinite(live)
    assert both.mean() > 0.5
    # the published frame is the one rendered at the last step, so allow what one step of a standing robot can change
    np.testing.assert_allclose(depth[both], live[both], atol=0.05)


def test_the_dropdown_selection_switches_the_robot(env, feed_dir):
    robot = env.unwrapped.scene["robot"]
    pose = robot.data.root_state_w[3:4, :7].clone()
    half = math.pi / 2  # turn env 3 half way round, so it sees something other than env 0 does
    pose[0, 3:7] = torch.tensor([math.cos(half / 2), 0.0, 0.0, math.sin(half / 2)], device=pose.device)
    robot.write_root_pose_to_sim(pose, env_ids=torch.tensor([3], device=pose.device))
    cf.write_selection(feed_dir, 3)
    step(env)
    frame = cf.read_frame(feed_dir)
    assert frame["env"] == 3
    depth = cf.frame_arrays(frame)[0]
    live = camera_depth(env, 3)
    both = np.isfinite(depth) & np.isfinite(live)
    np.testing.assert_allclose(depth[both], live[both], atol=0.2)
    cf.write_selection(feed_dir, 0)
    step(env)
    assert cf.read_frame(feed_dir)["env"] == 0


def test_a_selection_past_the_last_robot_is_clamped(env, feed_dir):
    cf.write_selection(feed_dir, 999)
    step(env)
    assert cf.read_frame(feed_dir)["env"] == NUM_ENVS - 1
    cf.write_selection(feed_dir, 0)


@pytest.mark.skipif(BACKEND != "rtx", reason="only the RTX backend renders colour")
def test_rgb_is_published_on_rtx(env, feed_dir):
    step(env)
    rgb = cf.frame_arrays(cf.read_frame(feed_dir))[1]
    assert rgb is not None
    assert rgb.shape == (60, 106, 3)
    assert rgb.dtype == np.uint8
    assert rgb.std() > 0  # not a blank image
    assert cf.read_meta(feed_dir)["has_rgb"]


@pytest.mark.skipif(BACKEND != "raycast", reason="the ray-cast backend cannot render colour")
def test_no_rgb_on_raycast(env, feed_dir):
    step(env)
    assert cf.read_frame(feed_dir)["rgb"] is None
    assert not cf.read_meta(feed_dir)["has_rgb"]


def test_a_blind_env_is_refused():
    from types import SimpleNamespace

    from quadruped_go2_locomotion.camera_feed_wrapper import camera_settings

    with pytest.raises(ValueError, match="no depth camera"):
        camera_settings(SimpleNamespace(cfg=SimpleNamespace(), scene={}))


def test_the_default_window_shows_the_sensor_model_not_the_clean_render(env, feed_dir):
    """What you compare against the real RealSense Viewer: noisy, with holes, still inside the sensor's range."""
    env.raw = False
    try:
        step(env)
        frame = cf.read_frame(feed_dir)
        shown = cf.frame_arrays(frame)[0]
        live = camera_depth(env, 0)
        d = env.unwrapped.cfg.depth
        assert shown.shape == live.shape == (60, 106)
        assert bool(((shown == 0) | ((shown >= d.range.near) & (shown <= d.range.far))).all())
        both = (shown > 0) & np.isfinite(live)
        assert both.mean() > 0.3
        diff = np.abs(shown[both] - live[both])
        assert diff.mean() > 1e-4  # it is noisy
        assert diff.mean() < 0.1  # of the same scene
        assert (shown == 0).sum() > ((~np.isfinite(live)) | (live < d.range.near) | (live > d.range.far)).sum()  # with holes
    finally:
        env.raw = True
