# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""mdp.DepthImage on a real camera: clean in Play, noisy and delayed in training, settings from env.depth.

The noise maths itself is tested without a simulator in src/common/tests/test_depth_math_torch.py; this checks the term
reads the camera, takes its settings from the resolved config and resets with the episode. One backend per process:

    RUN_ISAAC_TESTS=1 CAMERA_BACKEND=raycast <isaac python> -m pytest src/env/tests/test_depth_sensor_isaac.py
    RUN_ISAAC_TESTS=1 CAMERA_BACKEND=rtx     <isaac python> -m pytest src/env/tests/test_depth_sensor_isaac.py
"""

import os
import sys

import pytest

if os.environ.get("RUN_ISAAC_TESTS") != "1":
    pytest.skip("needs Isaac Sim (set RUN_ISAAC_TESTS=1)", allow_module_level=True)

from isaaclab.app import AppLauncher

BACKEND = os.environ.get("CAMERA_BACKEND", "raycast")
_app = AppLauncher(headless=True, enable_cameras=BACKEND == "rtx").app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.managers import ObservationTermCfg  # noqa: E402

import quadruped_go2_locomotion  # noqa: E402, F401
from quadruped_go2_locomotion import vision_env_cfg as ve  # noqa: E402
from quadruped_go2_locomotion.terrains import terrain_config as _tc  # noqa: E402

FLAT_TERRAIN = _tc.DEFAULT_PATH.replace("terrain.yaml", "flat.yaml")
from quadruped_go2_locomotion.mdp import DepthImage  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "common")))
import depth_math_torch as dmt  # noqa: E402

NUM_ENVS = 4


@pytest.fixture(scope="module")
def env():
    cfg = ve.QuadrupedLocomotionVisionEnvCfg_PLAY()
    cfg.terrain_config = FLAT_TERRAIN  # geometry checks need a plane
    cfg.depth.backend = BACKEND
    cfg.depth.show_rgb = False
    cfg.scene.num_envs = NUM_ENVS
    e = gym.make("Quadruped-Locomotion-Go2-Rough-Vision-Play", cfg=cfg)
    e.reset()
    yield e
    e.close()


def advance(env, n=1):
    u = env.unwrapped
    zero = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)
    for _ in range(n):
        env.step(zero)
    if BACKEND == "rtx":
        for _ in range(4):
            u.sim.render()
        u.scene["depth_camera"].update(u.step_dt, force_recompute=True)


def clean_image(env):
    return env.unwrapped.scene["depth_camera"].data.output["distance_to_image_plane"][..., 0]


def make_term(env, **depth_overrides):
    """A DepthImage built from the env's depth settings with some of them changed (it reads them when built)."""
    d = env.unwrapped.cfg.depth
    saved = {}
    for path, value in depth_overrides.items():
        obj = d
        *parents, leaf = path.split(".")
        for p in parents:
            obj = getattr(obj, p)
        saved[path] = (obj, leaf, getattr(obj, leaf))
        setattr(obj, leaf, value)
    try:
        return DepthImage(ObservationTermCfg(func=DepthImage, params={}), env.unwrapped)
    finally:
        for obj, leaf, old in saved.values():
            setattr(obj, leaf, old)


def test_the_play_task_gives_the_clean_image_cut_to_the_sensor_range(env):
    advance(env, 2)
    term = make_term(env, add_noise=False)
    out = term(env.unwrapped)
    d = env.unwrapped.cfg.depth
    assert out.shape == (NUM_ENVS, d.image.height, d.image.width)
    assert out.dtype == torch.float32
    want = dmt.clip_range(clean_image(env), d.range.near, d.range.far)
    assert torch.equal(out, want)
    assert bool(((out == 0) | ((out >= d.range.near) & (out <= d.range.far))).all())


def test_with_every_noise_setting_at_zero_the_noisy_path_is_the_clean_one_less_the_left_strip(env):
    """The wiring check: if the term ignored env.depth, or reordered anything, this would differ. The strip the right
    imager cannot see is geometry, not noise, so it is the one thing left."""
    advance(env, 2)
    term = make_term(
        env,
        add_noise=True,
        **{
            "noise.disparity_px": 0.0,
            "noise.subpixel_steps": 0,
            "noise.dropout_1m": 0.0,
            "noise.shadow_max_width_px": 0,
            "noise.dead_patch_prob": 0.0,
            "timing.fps": 50.0,
            "timing.latency_ms": [0.0, 0.0],
        },
    )
    out = term(env.unwrapped)
    d = env.unwrapped.cfg.depth
    clean = dmt.clip_range(clean_image(env), d.range.near, d.range.far)
    fx_image = d.intrinsics.fx * d.image.width / d.intrinsics.width
    strip = dmt.occlusion_mask(clean, fx_image, d.noise.baseline_m, d.noise.occlusion_margin_px)
    want = torch.where(strip, torch.zeros_like(clean), clean).to(torch.float32)
    assert bool(strip.any())  # the camera really sees surfaces close enough to have a strip
    assert torch.allclose(out, want, atol=1e-6)


def test_training_noise_changes_the_image_and_loses_pixels(env):
    advance(env, 2)
    term = make_term(env, add_noise=True, **{"timing.latency_ms": [0.0, 0.0], "timing.fps": 50.0})
    out = term(env.unwrapped)
    d = env.unwrapped.cfg.depth
    clean = dmt.clip_range(clean_image(env), d.range.near, d.range.far).to(torch.float32)
    both = (out > 0) & (clean > 0)
    assert bool(both.any())
    assert float((out[both] - clean[both]).abs().mean()) > 1e-4  # it is noisy
    assert float((out[both] - clean[both]).abs().mean()) < 0.1  # but still the same scene
    assert int((out == 0).sum()) > int((clean == 0).sum())  # and has holes the render does not
    assert bool(((out == 0) | ((out >= d.range.near) & (out <= d.range.far))).all())


def test_the_settings_come_from_env_depth_at_build_time(env):
    term = make_term(
        env,
        add_noise=True,
        **{"noise.dropout_1m": 0.5, "noise.dropout_exp": 0.0, "noise.dropout_scale": [1.0, 1.0]},
    )
    advance(env, 2)
    out = term(env.unwrapped)
    clean = dmt.clip_range(clean_image(env), env.unwrapped.cfg.depth.range.near, env.unwrapped.cfg.depth.range.far)
    lost = ((out == 0) & (clean > 0)).float().mean() / (clean > 0).float().mean()
    assert float(lost) > 0.4


def test_reset_restarts_the_frame_history_of_just_those_envs(env):
    term = make_term(env, add_noise=True, **{"timing.latency_ms": [100.0, 100.0]})
    advance(env, 1)
    for _ in range(8):
        term(env.unwrapped)
    term.reset(torch.tensor([1], device=env.unwrapped.device))
    out = term(env.unwrapped)
    assert out.shape[0] == NUM_ENVS
    assert torch.isfinite(out).all()


def test_dropout_scale_is_drawn_per_env_inside_the_band(env):
    term = make_term(env, add_noise=True, **{"noise.dropout_scale": [0.2, 2.0]})
    scale = term.dropout_scale
    assert scale.shape == (NUM_ENVS,)
    assert bool(((scale >= 0.2) & (scale <= 2.0)).all())
    assert len(set(scale.tolist())) > 1  # not one number for everybody


def test_a_zero_width_band_means_every_env_gets_exactly_that_scale(env):
    term = make_term(env, add_noise=True, **{"noise.dropout_scale": [1.0, 1.0]})
    assert torch.equal(term.dropout_scale, torch.ones(NUM_ENVS, device=term.dropout_scale.device))


def test_reset_redraws_the_scale_of_just_those_envs(env):
    term = make_term(env, add_noise=True, **{"noise.dropout_scale": [0.2, 2.0]})
    before = term.dropout_scale.clone()
    term.reset(torch.tensor([1, 3], device=before.device))
    after = term.dropout_scale
    assert after[0] == before[0] and after[2] == before[2]
    assert after[1] != before[1] and after[3] != before[3]
    assert bool(((after >= 0.2) & (after <= 2.0)).all())


def test_a_larger_scale_loses_more_pixels(env):
    advance(env, 2)
    term = make_term(
        env,
        add_noise=True,
        **{"noise.dropout_1m": 0.1, "noise.dropout_exp": 0.0, "noise.dead_patch_prob": 0.0,
           "noise.shadow_max_width_px": 0, "timing.latency_ms": [0.0, 0.0], "timing.fps": 50.0},
    )
    term.dropout_scale = torch.tensor([0.0, 0.5, 1.0, 3.0], device=term.dropout_scale.device)[:NUM_ENVS]
    lost = torch.zeros(NUM_ENVS, device=term.dropout_scale.device)
    d = env.unwrapped.cfg.depth
    clean = dmt.clip_range(clean_image(env), d.range.near, d.range.far) > 0
    for _ in range(20):
        out = term(env.unwrapped)
        lost += ((out == 0) & clean).flatten(1).sum(1) / clean.flatten(1).sum(1) / 20
    assert float(lost[0]) < 0.15  # scale 0: only the left strip and noise pushing a pixel out of range
    assert bool((lost[1:] > lost[:-1] + 0.01).all()), lost.tolist()


def test_play_has_no_dropout_scale_because_it_adds_no_noise(env):
    term = make_term(env, add_noise=False)
    assert term.dropout_scale is None
    term.reset(torch.tensor([0], device=env.unwrapped.device))  # must not fail


def test_dead_patches_are_drawn_per_episode_with_the_set_probability(env):
    on = make_term(env, add_noise=True, **{"noise.dead_patch_prob": 1.0})
    assert bool(on.dead_enabled.all())
    assert on.dead_mask.shape == (NUM_ENVS, *on._shape) and on.dead_mask.dtype == torch.bool
    assert bool(on.dead_mask.flatten(1).any(1).all())
    off = make_term(env, add_noise=True, **{"noise.dead_patch_prob": 0.0})
    assert not bool(off.dead_enabled.any()) and not bool(off.dead_mask.any())


def test_dead_patches_come_through_as_pixels_with_no_reading(env):
    advance(env, 2)
    term = make_term(env, add_noise=True, **{"noise.dead_patch_prob": 1.0, "timing.latency_ms": [0.0, 0.0], "timing.fps": 50.0})
    out = term(env.unwrapped)
    assert bool((out[term.dead_mask] == 0).all())
    assert float((out == 0).float().mean()) > float(term.dead_mask.float().mean()) - 1e-6


def test_dead_patches_are_held_for_the_hold_time_then_move(env):
    held = make_term(env, add_noise=True, **{"noise.dead_patch_prob": 1.0, "noise.dead_patch_hold_s": [100.0, 100.0]})
    before = held.dead_mask.clone()
    for _ in range(5):
        held(env.unwrapped)
    assert torch.equal(held.dead_mask, before)
    step_s = env.unwrapped.step_dt
    moving = make_term(env, add_noise=True, **{"noise.dead_patch_prob": 1.0, "noise.dead_patch_hold_s": [step_s, step_s]})
    first = moving.dead_mask.clone()
    for _ in range(3):
        moving(env.unwrapped)
    assert not torch.equal(moving.dead_mask, first)


def test_reset_draws_new_dead_patches_for_just_those_envs(env):
    term = make_term(env, add_noise=True, **{"noise.dead_patch_prob": 1.0, "noise.dead_patch_hold_s": [100.0, 100.0]})
    before = term.dead_mask.clone()
    term.reset(torch.tensor([1, 3], device=before.device))
    after = term.dead_mask
    assert torch.equal(after[0], before[0]) and torch.equal(after[2], before[2])
    assert not torch.equal(after[1], before[1]) and not torch.equal(after[3], before[3])


def test_play_has_no_dead_patches_because_it_adds_no_noise(env):
    term = make_term(env, add_noise=False)
    assert term.dead_mask is None and term.dead_enabled is None
