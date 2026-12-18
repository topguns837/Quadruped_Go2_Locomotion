# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Part 2: the depth camera is where the sensor file says it is, and stays there while the robot turns and pitches.

The scene is a flat floor with one wall at a known place. The robot is put in different poses and every assertion is on
the DEPTH IMAGE, compared with plain geometry. (The pose Isaac Lab reports for a camera is not evidence: by default
``camera.data.quat_w_world`` keeps the startup pose.) One backend per process, because Kit starts once:

    RUN_ISAAC_TESTS=1 CAMERA_BACKEND=raycast <isaac python> -m pytest src/env/tests/test_camera_isaac.py
    RUN_ISAAC_TESTS=1 CAMERA_BACKEND=rtx     <isaac python> -m pytest src/env/tests/test_camera_isaac.py
"""

import math
import os
import sys

import pytest

if os.environ.get("RUN_ISAAC_TESTS") != "1":
    pytest.skip("needs Isaac Sim (set RUN_ISAAC_TESTS=1)", allow_module_level=True)

from isaaclab.app import AppLauncher

BACKEND = os.environ.get("CAMERA_BACKEND", "raycast")
_app = AppLauncher(headless=True, enable_cameras=BACKEND == "rtx").app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402

from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

import quadruped_go2_locomotion  # noqa: E402, F401
from quadruped_go2_locomotion import vision_env_cfg as ve  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "common")))
import depth_geometry as dg  # noqa: E402
import sensor_config as sc  # noqa: E402

WALL_X = 3.0  # world x of the wall's near face, m
SIZE = 40.0
BASE_Z = 0.6  # the robot is held clear of the floor; nothing is simulated between poses
MOUNT = sc.load_sensor("d435_front")["mount"]
K = np.array(sc.intrinsic_matrix(sc.load_sensor("d435_front")["intrinsics"], 106, 60)).reshape(3, 3)


def floor_and_wall(difficulty, cfg):
    floor = trimesh.creation.box((SIZE, SIZE, 0.2))
    floor.apply_translation((SIZE / 2, SIZE / 2, -0.1))
    wall = trimesh.creation.box((0.2, SIZE, 4.0))
    wall.apply_translation((SIZE / 2 + WALL_X + 0.1, SIZE / 2, 2.0))
    return [floor, wall], np.array([SIZE / 2, SIZE / 2, 0.0])


@configclass
class FloorAndWallCfg(SubTerrainBaseCfg):
    function = floor_and_wall


def make_cfg():
    cfg = ve.QuadrupedLocomotionVisionEnvCfg_PLAY()
    cfg.terrain_config = None  # this test builds its own floor and wall below
    cfg.depth.backend = BACKEND
    cfg.scene.num_envs = 1
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(SIZE, SIZE), num_rows=1, num_cols=1, border_width=0.0, sub_terrains={"wall": FloorAndWallCfg()}
    )
    cfg.scene.terrain.visual_material = None
    return cfg


@pytest.fixture(scope="module")
def env():
    e = gym.make("Quadruped-Locomotion-Go2-Rough-Vision-Play", cfg=make_cfg()).unwrapped
    e.reset()
    yield e
    e.close()


def rotation(yaw_deg, pitch_deg):
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    return rz @ ry


def camera_origin(yaw_deg, pitch_deg):
    return np.array([0.0, 0.0, BASE_Z]) + rotation(yaw_deg, pitch_deg) @ np.array([MOUNT["x"], MOUNT["y"], MOUNT["z"]])


def depth_at(env, yaw_deg, pitch_deg):
    """Put the base at (0, 0, BASE_Z) with this yaw and nose-down pitch and return the depth image, (60, 106) metres."""
    from isaaclab.utils.math import quat_from_euler_xyz

    q = quat_from_euler_xyz(
        torch.tensor([0.0]), torch.tensor([math.radians(pitch_deg)]), torch.tensor([math.radians(yaw_deg)])
    ).to(env.device)
    robot = env.scene["robot"]
    pose = torch.cat([torch.tensor([[0.0, 0.0, BASE_Z]], device=env.device), q], dim=1)
    robot.write_root_pose_to_sim(pose)
    robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=env.device))
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, torch.zeros_like(robot.data.default_joint_vel))
    env.sim.forward()
    if BACKEND == "rtx":
        for _ in range(6):  # the renderer is a few frames behind the physics state
            env.sim.render()
    camera = env.scene["depth_camera"]
    camera.update(env.step_dt, force_recompute=True)
    image = camera.data.output["distance_to_image_plane"][0, ..., 0].detach().cpu().numpy().astype(np.float64)
    return np.where(np.isfinite(image), image, 0.0)


def centre(image):
    return float(image[29:31, 52:54].mean())


# -- the wall: with the base pitched nose-up by the mount's tilt, the optical axis is horizontal -----------------------
LEVEL = -MOUNT["pitch_deg"]


def wall_depth_at_centre(yaw_deg):
    """Analytic image-plane depth of the wall, averaged over the pixels ``centre`` reads (level optical axis).

    The principal point is not the middle of those pixels (it is about 0.6 px to their right), so each pixel's ray is a
    little off the optical axis, and on a wall seen at an angle that changes the z-depth by about 2 cm at 30 degrees.
    The ray-cast backend honours the measured principal point; the RTX camera has it at the image centre (known
    difference, 0.6 px), so its pixels are those of an ideal centred pinhole.
    """
    yaw = math.radians(yaw_deg)
    fx = K[0, 0]
    cx = K[0, 2] if BACKEND == "raycast" else 106 / 2
    origin_x = camera_origin(yaw_deg, LEVEL)[0]
    depths = [(WALL_X - origin_x) / (math.cos(yaw) + ((u + 0.5 - cx) / fx) * math.sin(yaw)) for u in (52, 53)]
    return float(np.mean(depths))


@pytest.mark.parametrize("yaw", [0.0, 20.0, -30.0])
def test_distance_to_the_wall_as_the_robot_turns(env, yaw):
    assert centre(depth_at(env, yaw, LEVEL)) == pytest.approx(wall_depth_at_centre(yaw), abs=0.02)


@pytest.mark.parametrize("yaw", [180.0, 150.0])
def test_no_wall_when_the_robot_faces_away(env, yaw):
    d = centre(depth_at(env, yaw, LEVEL))
    assert d == 0.0 or d > 8.0


def test_turning_back_gives_the_same_image_again(env):
    first = depth_at(env, 15.0, LEVEL)
    depth_at(env, 120.0, LEVEL)
    assert np.median(np.abs(depth_at(env, 15.0, LEVEL) - first)) < 0.005


# -- the floor: height and tilt of the camera, read back from the image -----------------------------------------------
@pytest.mark.parametrize("yaw", [180.0, 120.0, -140.0])
@pytest.mark.parametrize("base_pitch", [-10.0, 0.0, 10.0])
def test_floor_fit_recovers_the_mount(env, yaw, base_pitch):
    image = depth_at(env, yaw, base_pitch)
    image[image > 3.0] = 0.0
    fit = dg.fit_floor(image, K, tolerance=0.01)
    assert fit.height == pytest.approx(camera_origin(yaw, base_pitch)[2], abs=0.005)
    assert fit.pitch_deg == pytest.approx(MOUNT["pitch_deg"] + base_pitch, abs=0.5)
    assert fit.roll_deg == pytest.approx(0.0, abs=0.5)


# -- the model: same place as the sensor, because it is placed from the same values ------------------------------------
def test_the_model_is_mounted_at_the_sensor_pose(env):
    model = env.cfg.scene.depth_camera_model
    camera = env.cfg.scene.depth_camera
    assert model.prim_path.endswith("/Robot/base/d435_model")
    assert tuple(model.init_state.pos) == tuple(camera.offset.pos)
    assert tuple(model.init_state.rot) == tuple(camera.offset.rot)


def test_the_model_is_on_the_stage(env):
    import omni.usd

    prim = omni.usd.get_context().get_stage().GetPrimAtPath("/World/envs/env_0/Robot/base/d435_model")
    assert prim.IsValid()
