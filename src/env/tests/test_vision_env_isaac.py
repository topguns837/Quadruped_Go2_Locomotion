# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Rough-Vision task: the depth camera is built from env.depth, after Hydra has applied its overrides.

Needs Isaac Sim and a GPU:  RUN_ISAAC_TESTS=1 <isaac python> -m pytest src/env/tests/test_vision_env_isaac.py
"""

import math
import os
import sys

import pytest

if os.environ.get("RUN_ISAAC_TESTS") != "1":
    pytest.skip("needs Isaac Sim (set RUN_ISAAC_TESTS=1)", allow_module_level=True)

from isaaclab.app import AppLauncher

_app = AppLauncher(headless=True).app

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src", "training"))

import gymnasium as gym  # noqa: E402
import train_profile as tp  # noqa: E402
from profile_resolve import resolve_cfgs  # noqa: E402

import quadruped_go2_locomotion  # noqa: E402, F401

TASK = "Quadruped-Locomotion-Go2-Rough-Vision"
BLIND = "Quadruped-Locomotion-Go2"


def resolved(*overrides: str, task: str = TASK):
    env_cfg, _ = resolve_cfgs(task, list(overrides))
    return env_cfg


def finalized(*overrides: str):
    from quadruped_go2_locomotion.vision_env_cfg import finalize_cfg

    return finalize_cfg(resolved(*overrides))


@pytest.mark.parametrize("task", [TASK, TASK + "-Play"])
def test_the_tasks_are_registered(task):
    assert task in gym.registry


def test_the_blind_task_has_no_camera_and_no_depth_settings():
    cfg = resolved(task=BLIND)
    assert not hasattr(cfg, "depth")
    assert getattr(cfg.scene, "depth_camera", None) is None


def test_code_defaults_are_the_shipped_sensor_file():
    import sensor_config

    sensor = sensor_config.load_sensor("d435_front")
    depth = resolved().depth.to_dict()
    for section, values in sensor.items():
        for key, value in values.items():
            got = depth[section][key]
            assert (list(got) if isinstance(value, list) else got) == value, f"{section}.{key}"


def test_the_default_camera_sits_at_the_mount():
    cam = finalized().scene.depth_camera
    assert tuple(cam.offset.pos) == (0.29, 0.0175, 0.1225)
    assert cam.offset.convention == "world"
    half = math.radians(23.0) / 2
    assert tuple(cam.offset.rot) == pytest.approx((math.cos(half), 0.0, math.sin(half), 0.0))


def test_an_override_of_the_mount_reaches_the_sensor():
    """The trap this exists for: __post_init__ runs before the overrides."""
    cam = finalized("env.depth.mount.pitch_deg=30.0", "env.depth.mount.x=0.31").scene.depth_camera
    assert cam.offset.pos[0] == 0.31
    half = math.radians(30.0) / 2
    assert tuple(cam.offset.rot) == pytest.approx((math.cos(half), 0.0, math.sin(half), 0.0))


def test_raycast_is_the_default_backend():
    from isaaclab.sensors import RayCasterCameraCfg

    cam = finalized().scene.depth_camera
    assert isinstance(cam, RayCasterCameraCfg)
    assert cam.data_types == ["distance_to_image_plane"]
    assert (cam.pattern_cfg.width, cam.pattern_cfg.height) == (106, 60)


def test_rtx_backend():
    from isaaclab.sensors import TiledCameraCfg

    cam = finalized("env.depth.backend=rtx").scene.depth_camera
    assert isinstance(cam, TiledCameraCfg)
    assert cam.data_types == ["distance_to_image_plane"]
    assert (cam.width, cam.height) == (106, 60)
    assert cam.spawn.clipping_range[0] == pytest.approx(0.01)


def test_unknown_backend_is_refused():
    with pytest.raises(ValueError, match="povray"):
        finalized("env.depth.backend=povray")


def test_a_depth_profile_resolves_end_to_end(tmp_path):
    path = tmp_path / "depth.yaml"
    path.write_text(
        "experiment_name: e\nrun_dir: r\nnum_phases: 1\nperception: {sensor: d435_front}\n"
        "phases: [{name: a, iterations: 1}]\n"
    )
    profile = tp.load_profile(str(path))
    cfg = resolved(*tp.format_overrides(tp.effective_overrides(profile, 0)))
    assert cfg.depth.sensor == "d435_front"
    assert cfg.depth.mount.pitch_deg == 23.0


def test_the_environment_builds_and_produces_a_depth_image():
    cfg = resolved("env.depth.mount.pitch_deg=30.0")
    cfg.scene.num_envs = 2
    env = gym.make(TASK, cfg=cfg)
    try:
        env.reset()
        camera = env.unwrapped.scene["depth_camera"]
        # built from the overridden value by the environment itself: no caller has to remember finalize_cfg
        assert env.unwrapped.cfg.scene.depth_camera.offset.rot[2] == pytest.approx(math.sin(math.radians(15.0)))
        image = camera.data.output["distance_to_image_plane"]
        assert tuple(image.shape) == (2, 60, 106, 1)
        # the depth actor reads group ``depth``: the flat image in metres (0 = no reading, never beyond the sensor's range).
        # Checked here because a second gym.make in one process hangs Kit.
        obs, _ = env.reset()
        assert tuple(env.unwrapped.observation_manager.group_obs_dim["depth"]) == (60 * 106,)
        depth = obs["depth"]
        assert tuple(depth.shape) == (2, 60 * 106) and bool((depth >= 0).all()) and bool((depth <= 2.0 + 1e-4).all())
        assert tuple(env.unwrapped.observation_manager.group_obs_dim["policy"]) == (288,)  # the blind group is unchanged
    finally:
        env.close()


@pytest.mark.parametrize("task", [TASK, TASK + "-Play"])
def test_the_camera_rays_are_off_unless_asked_for(task):
    from quadruped_go2_locomotion.vision_env_cfg import finalize_cfg

    assert finalize_cfg(resolved(task=task)).scene.depth_camera.debug_vis is False


def test_the_camera_rays_can_still_be_switched_on_for_debugging():
    from quadruped_go2_locomotion.vision_env_cfg import finalize_cfg

    cfg = finalize_cfg(resolved("env.depth.show_rays=true", task=TASK + "-Play"))
    assert cfg.scene.depth_camera.debug_vis is True


def test_play_always_shows_the_camera_model_but_never_the_ray_dots():
    """The ray dots cost about a quarter of the sim's speed with 50 robots; the model is how the mount is checked by eye."""
    play = resolved(task=TASK + "-Play").depth
    assert play.show_model is True
    assert play.show_rays is False


def test_training_draws_neither():
    train = resolved().depth
    assert (train.show_model, train.show_rays) == (False, False)


def test_training_adds_the_sensor_noise_and_play_does_not():
    """Play and eval compare clean depth like for like; training must see what the real camera gives."""
    assert resolved().depth.add_noise is True
    assert resolved(task=TASK + "-Play").depth.add_noise is False


def test_the_sensor_noise_can_be_switched_off_for_a_clean_ablation():
    assert resolved("env.depth.add_noise=false").depth.add_noise is False
