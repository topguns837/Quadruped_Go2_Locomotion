# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The depth image the policy sees: the camera's clean render made to look like a RealSense D435's.

``DepthImage`` reads ``scene["depth_camera"]`` (either backend: ray-cast or RTX, both give ``distance_to_image_plane``)
and, when ``env.cfg.depth.add_noise`` is on (training), adds the sensor's depth noise, quantization and holes, then the
camera's frame rate and latency. The maths is in ``src/common/depth_math_torch.py``, the same code the live camera window
uses, so what the policy trains on is exactly what you compare against the real camera. With ``add_noise`` off (Play,
eval, sim2sim) it is the clean render, only cut to the sensor's range.

Pixels with no reading are 0.0 everywhere (depth_math.INVALID). Output is metres, shape (num_envs, H, W).
"""

from __future__ import annotations

import os
import sys

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

_COMMON = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))), "common")
if _COMMON not in sys.path:
    sys.path.append(_COMMON)
import depth_math_torch as dmt  # noqa: E402


def sensor_noise_kwargs(depth_cfg) -> dict:
    """The keyword arguments of ``depth_math_torch.apply_sensor_noise`` for an ``env.depth`` config, except ``dropout_scale``
    (a per-env, per-episode draw that ``DepthImage`` owns; the live window uses 1.0, the fitted floor) and ``dead_mask``
    (the large dead areas, which ``DepthImage`` holds for seconds; the live window shows none).

    ``fx`` is the sensor's own focal length: the metric noise happens at the sensor's resolution, not at the policy's
    106x60. ``sensor_width`` lets the model scale it to the image it is given, for the left occlusion strip.
    """
    d = depth_cfg
    return dict(
        fx=d.intrinsics.fx,
        baseline_m=d.noise.baseline_m,
        disparity_px=d.noise.disparity_px,
        subpixel_steps=d.noise.subpixel_steps,
        dropout_1m=d.noise.dropout_1m,
        dropout_exp=d.noise.dropout_exp,
        noise_corr_px=d.noise.noise_corr_px,
        occlusion_margin_px=d.noise.occlusion_margin_px,
        shadow_max_width_px=d.noise.shadow_max_width_px,
        near=d.range.near,
        far=d.range.far,
        sensor_width=d.intrinsics.width,
    )


class DepthImage(ManagerTermBase):
    """Noisy, rate-limited, delayed depth image (or the clean one, when ``env.cfg.depth.add_noise`` is False).

    Reads its settings from ``env.cfg.depth`` when the env is built, i.e. after Hydra overrides, so a profile's
    ``env.depth.noise.*`` / ``env.depth.timing.*`` reach it. Set ``noise=None`` on the ObsTerm: the noise is internal.
    The per-env state resets with the episode:

    - ``dropout_scale``: one number per env, drawn uniformly from ``env.depth.noise.dropout_scale`` [min, max], that
      stretches the single-pixel dropout of the far floor, so the policy sees cleaner and dirtier floors than the one measured;
    - the large dead areas: with probability ``dead_patch_prob`` an episode has them (``dead_enabled``); the set of 1-3
      areas (``dead_mask``, (N, H, W) bool) is kept for a time drawn from ``dead_patch_hold_s`` and then replaced by a new
      one, as glare moves when the robot does.

    Both are ``None`` when ``add_noise`` is off.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        d = env.cfg.depth
        self._near, self._far = d.range.near, d.range.far
        self._noise = sensor_noise_kwargs(d)
        self.add_noise = bool(d.add_noise)
        self._scale_band = tuple(float(x) for x in d.noise.dropout_scale)
        self._dead_prob = float(d.noise.dead_patch_prob)
        self._dead_coverage = tuple(float(x) for x in d.noise.dead_patch_coverage)
        self._dead_hold = tuple(float(x) for x in d.noise.dead_patch_hold_s)
        self._shape = (d.image.height, d.image.width)
        self._dt = env.step_dt
        self._device = env.device
        self.dropout_scale = self._draw_scale(env.num_envs) if self.add_noise else None
        self.dead_enabled = None
        self.dead_mask = None
        self._dead_left = None
        if self.add_noise:
            n = env.num_envs
            self.dead_enabled = torch.zeros(n, dtype=torch.bool, device=self._device)
            self.dead_mask = torch.zeros((n, *self._shape), dtype=torch.bool, device=self._device)
            self._dead_left = torch.zeros(n, device=self._device)
            self._new_episode_patches(torch.arange(n, device=self._device))
        self._stream = (
            dmt.DepthStream(
                env.num_envs,
                d.image.height,
                d.image.width,
                dt=env.step_dt,
                fps=d.timing.fps,
                latency_ms=d.timing.latency_ms,
                device=env.device,
            )
            if self.add_noise
            else None
        )

    def _draw_scale(self, n: int) -> torch.Tensor:
        lo, hi = self._scale_band
        return lo + (hi - lo) * torch.rand(n, device=self._device)

    def _draw_patches(self, ids: torch.Tensor) -> None:
        """New dead areas, and a new hold time, for the envs ``ids`` that have them."""
        if len(ids) == 0:
            return
        h, w = self._shape
        self.dead_mask[ids] = dmt.dead_patch_masks(len(ids), h, w, device=self._device, coverage=self._dead_coverage)
        lo, hi = self._dead_hold
        self._dead_left[ids] = lo + (hi - lo) * torch.rand(len(ids), device=self._device)

    def _new_episode_patches(self, ids: torch.Tensor) -> None:
        self.dead_enabled[ids] = torch.rand(len(ids), device=self._device) < self._dead_prob
        self.dead_mask[ids] = False
        self._draw_patches(ids[self.dead_enabled[ids]])

    def reset(self, env_ids=None):
        if self._stream is None:
            return
        if env_ids is None:
            self._stream.reset(None)
            self.dropout_scale = self._draw_scale(len(self.dropout_scale))
            self._new_episode_patches(torch.arange(len(self.dropout_scale), device=self._device))
        else:
            ids = torch.as_tensor(env_ids, device=self._device, dtype=torch.long)
            self._stream.reset(ids)
            self.dropout_scale[ids] = self._draw_scale(len(ids))
            self._new_episode_patches(ids)

    def _advance_patches(self) -> torch.Tensor | None:
        """Run the hold timers one control step; the areas of envs whose time is up move. None when no env has any."""
        if not bool(self.dead_enabled.any()):
            return None
        self._dead_left -= self._dt * self.dead_enabled
        self._draw_patches(torch.nonzero(self.dead_enabled & (self._dead_left <= 0.0)).squeeze(-1))
        return self.dead_mask

    def __call__(self, env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg = SceneEntityCfg("depth_camera")) -> torch.Tensor:
        clean = env.scene[sensor_cfg.name].data.output["distance_to_image_plane"][..., 0]
        if not self.add_noise:
            return dmt.clip_range(clean, self._near, self._far).to(torch.float32)
        noisy = dmt.apply_sensor_noise(
            clean, dropout_scale=self.dropout_scale, dead_mask=self._advance_patches(), **self._noise
        )
        return self._stream.step(noisy)


class DepthImageFlat(DepthImage):
    """:class:`DepthImage` with each env's image flattened to ``(num_envs, H*W)``, the 2D shape an observation group and
    RSL-RL's rollout storage expect. The depth actor-critic (``agents/actor_critic_depth.py``) folds it back into an image."""

    def __call__(self, env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg = SceneEntityCfg("depth_camera")) -> torch.Tensor:
        return super().__call__(env, sensor_cfg).flatten(start_dim=1)


class DefmDepthFeature(DepthImage):
    """:class:`DepthImage` followed by the frozen DeFM EfficientNet-B0: ``(num_envs, 192)`` features instead of pixels.

    The noise, holes, frame rate and latency are those of ``DepthImage``; the encoder (``modules/defm_encoder.py``, weights from
    ``resources/fetch_defm.sh``) sees what the policy would have seen as pixels. Select with ``env.depth.encoder: defm`` together
    with ``agent.policy.encoder: features``. Frozen and under ``no_grad``: nothing here trains.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        from ..modules.defm_encoder import DefmDepthEncoder

        self._defm = DefmDepthEncoder(height=self._shape[0], width=self._shape[1], chunk=256, half=True).to(env.device)

    def __call__(self, env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg = SceneEntityCfg("depth_camera")) -> torch.Tensor:
        image = super().__call__(env, sensor_cfg)
        return self._defm(image.flatten(start_dim=1))
