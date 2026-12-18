# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Publish the depth camera's image (and RGB, on the RTX backend) of one robot for the live viewer window.

One wrapper serves play, training and tests. It reads ``scene["depth_camera"]`` after each step and hands the selected
env's image to :class:`camera_feed.FeedWriter`; the viewer (``src/common/camera_viewer.py``) is a separate process.
"""

from __future__ import annotations

import os
import sys

import gymnasium as gym
import numpy as np

_COMMON = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))), "common")
if _COMMON not in sys.path:
    sys.path.append(_COMMON)
import camera_feed  # noqa: E402
import depth_math_torch  # noqa: E402

from .mdp.depth_sensor import sensor_noise_kwargs  # noqa: E402


def camera_settings(unwrapped) -> tuple[str, float, float]:
    """(backend, near, far) of the env's depth camera; ValueError when the env is blind."""
    depth = getattr(unwrapped.cfg, "depth", None)
    if depth is None or "depth_camera" not in unwrapped.scene.keys():
        raise ValueError(
            "this env has no depth camera, so there is nothing to show: use a Rough-Vision task or a profile with a "
            "perception: block"
        )
    return depth.backend, depth.range.near, depth.range.far


def _to_uint8_rgb(image) -> np.ndarray:
    array = image.detach().cpu().numpy()
    if array.dtype != np.uint8:  # float colour is 0..1 in some Isaac Lab versions
        array = np.clip(array * (255.0 if array.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    return array[..., :3]


class CameraFeedWrapper(gym.Wrapper):
    """Writes the selected robot's camera image to ``directory`` every ``1/hz`` s of sim time (``hz=0``: every step).

    The depth shown is the render through the D435 sensor model (depth noise, quantization, holes), the same code the
    policy's ``mdp.DepthImage`` uses, so it can be compared with RealSense Viewer; ``raw=True`` shows the clean render. It
    is a separate sample of the noise, not the very frame the policy got, and has no frame-rate/latency (those are not
    visible in a still view). ``raw`` can be changed at any time.
    """

    def __init__(
        self, env, directory: str = camera_feed.DEFAULT_DIR, hz: float = 10.0, initial_env: int = 0, raw: bool = False
    ):
        super().__init__(env)
        self.raw = raw
        backend, near, far = camera_settings(env.unwrapped)
        self.writer = camera_feed.FeedWriter(
            directory,
            num_envs=env.unwrapped.num_envs,
            backend=backend,
            near=near,
            far=far,
            hz=hz,
            initial_env=initial_env,
        )

    def _fetch(self, index: int):
        output = self.env.unwrapped.scene["depth_camera"].data.output
        image = output["distance_to_image_plane"][index, ..., 0]
        if self.raw:
            depth = image.detach().cpu().numpy()
        else:
            noisy = depth_math_torch.apply_sensor_noise(image, **sensor_noise_kwargs(self.env.unwrapped.cfg.depth))
            depth = noisy.cpu().numpy()
        rgb = _to_uint8_rgb(output["rgb"][index]) if "rgb" in output else None
        return depth, rgb

    def step(self, action):
        result = super().step(action)
        unwrapped = self.env.unwrapped
        self.writer.publish(
            self._fetch, step=int(unwrapped.common_step_counter), time_s=float(unwrapped.common_step_counter * unwrapped.step_dt)
        )
        return result
