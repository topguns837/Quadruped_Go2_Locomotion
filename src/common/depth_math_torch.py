# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""torch twin of ``depth_math``: the D435's depth noise on a whole batch of images, and the frame-rate/latency stream.

``depth_math.apply_sensor_noise`` is the reference (numpy, one image at a time, used by the fit tool, MuJoCo and the
robot); this module does the same steps 1-4 for ``(N, H, W)`` tensors on the GPU so training can afford it, and adds step 5
(``DepthStream``): the real camera hands over a frame every 1/fps seconds and 40-140 ms late, not every control step.
``src/common/tests/test_depth_math_torch.py`` holds the two to each other.

Isaac Lab's python only (torch); nothing here needs Kit, so it also runs in plain unit tests there. The maths is float64
inside, like the numpy version, so a pixel never lands on the other side of a quantization step because of rounding.
"""

from __future__ import annotations

import math

import torch

INVALID = 0.0


def _valid(d: torch.Tensor) -> torch.Tensor:
    return torch.isfinite(d) & (d > 0)


def clip_range(depth: torch.Tensor, near: float, far: float) -> torch.Tensor:
    """INVALID wherever the depth is outside ``[near, far]`` or has no reading (zero, negative, NaN, inf)."""
    keep = _valid(depth) & (depth >= near) & (depth <= far)
    return torch.where(keep, depth, torch.zeros_like(depth))


def occlusion_shadow_mask(
    depth: torch.Tensor, fx_image: float, baseline_m: float, max_width_px: int, min_jump_px: float = 1.0
) -> torch.Tensor:
    """True on the far pixels a nearer surface hides from the right imager (see ``depth_math.occlusion_shadow_mask``).

    In each row, where a pixel is nearer than its left neighbour by at least ``min_jump_px`` of disparity, the far pixels
    to its left, as many as the disparity jump rounded up (at most ``max_width_px``), are marked. ``depth`` is (..., H, W).
    """
    if max_width_px < 0:
        raise ValueError(f"max_width_px must be >= 0, got {max_width_px}")
    out = torch.zeros(depth.shape, dtype=torch.bool, device=depth.device)
    if max_width_px == 0 or depth.shape[-1] < 2:
        return out
    ok = _valid(depth)
    disp = torch.where(ok, fx_image * baseline_m / torch.where(ok, depth, torch.ones_like(depth)), torch.zeros_like(depth))
    near = disp[..., 1:]
    jump = torch.where(ok[..., :-1] & ok[..., 1:], near - disp[..., :-1], torch.zeros_like(near))
    width = torch.where(
        jump >= min_jump_px, torch.clamp(torch.ceil(jump - 1e-9), max=float(max_width_px)), torch.zeros_like(jump)
    ).to(torch.int64)
    n = depth.shape[-1] - 1
    for k in range(int(width.max().item()) if width.numel() else 0):
        behind = ok[..., : n - k] & (disp[..., : n - k] < near[..., k:])
        out[..., : n - k] |= (width[..., k:] > k) & behind
    return out


def dropout_probability(depth: torch.Tensor, dropout_1m: float, dropout_exp: float, scale=1.0) -> torch.Tensor:
    """Chance that a pixel has no reading, ``scale * dropout_1m * z ** dropout_exp`` from 0 to 1 (``depth_math.dropout_probability``).

    ``scale`` is a number, or a tensor of one per env (N,) for a batch (N, H, W). Pixels with no reading get 0.
    """
    if not 0.0 <= dropout_1m <= 1.0:
        raise ValueError(f"dropout_1m must be in [0, 1], got {dropout_1m}")
    if dropout_exp < 0.0:
        raise ValueError(f"dropout_exp must be >= 0, got {dropout_exp}")
    d = depth.to(torch.float64)
    scale = torch.as_tensor(scale, dtype=torch.float64, device=d.device)
    if bool((scale < 0).any()):
        raise ValueError("dropout scale must be >= 0")
    if scale.ndim == 1:
        if d.ndim != 3 or scale.shape[0] != d.shape[0]:
            raise ValueError(f"a per-env dropout scale of shape {tuple(scale.shape)} needs a depth batch (N, H, W) with N={scale.shape[0]}")
        scale = scale[:, None, None]
    ok = _valid(d)
    p = scale * dropout_1m * torch.where(ok, d, torch.ones_like(d)) ** dropout_exp
    return torch.where(ok, p.clamp(0.0, 1.0), torch.zeros_like(p))


def speckle_mask(prob: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Random single-pixel holes, each pixel with its own probability ``prob`` (``depth_math.speckle_mask``)."""
    return torch.rand(prob.shape, device=prob.device, generator=generator, dtype=prob.dtype) < prob


def smooth_noise(
    shape: tuple[int, ...], sigma_px: float, generator: torch.Generator | None = None, device: str | torch.device = "cpu"
) -> torch.Tensor:
    """Unit-variance Gaussian noise whose neighbours are correlated over ``sigma_px`` pixels (``depth_math.smooth_noise``).

    ``shape`` is (..., H, W), float64. White noise with ``ceil(3 * sigma_px)`` extra pixels on every side is blurred by a
    separable Gaussian (taps scaled so the spread stays 1) and only the valid part is kept, so the edges are as noisy as
    the middle. ``sigma_px = 0`` is plain independent noise.
    """
    if sigma_px < 0.0:
        raise ValueError(f"sigma_px must be >= 0, got {sigma_px}")
    if sigma_px == 0.0:
        return torch.randn(shape, device=device, generator=generator, dtype=torch.float64)
    r = int(math.ceil(3.0 * sigma_px))
    taps = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float64) / sigma_px) ** 2)
    taps = (taps / torch.sqrt((taps**2).sum())).tolist()
    h, w = shape[-2:]
    x = torch.randn((*shape[:-2], h + 2 * r, w + 2 * r), device=device, generator=generator, dtype=torch.float64)
    cols = sum(t * x[..., :, i : i + w] for i, t in enumerate(taps))
    return sum(t * cols[..., i : i + h, :] for i, t in enumerate(taps))


def dead_patch_masks(
    n: int,
    height: int,
    width: int,
    generator: torch.Generator | None = None,
    device: str | torch.device = "cpu",
    *,
    coverage: tuple[float, float] = (0.05, 0.30),
    n_patches: tuple[int, int] = (1, 3),
) -> torch.Tensor:
    """``n`` images of large dead areas (``depth_math.dead_patch_mask``, all at once): True = no reading.

    Each image gets ``n_patches`` smooth-edged irregular regions, together covering about ``coverage`` of it; three in four
    are centred near an image border. Same recipe as the numpy generator, vectorised over the images.
    """
    lo, hi = coverage
    if not 0.0 <= lo <= hi <= 1.0:
        raise ValueError(f"coverage must be 0 <= low <= high <= 1, got {coverage}")
    if not 1 <= n_patches[0] <= n_patches[1]:
        raise ValueError(f"n_patches must be 1 <= low <= high, got {n_patches}")
    out = torch.zeros((n, height, width), dtype=torch.bool, device=device)
    if n == 0:
        return out
    kw = dict(device=device, generator=generator)

    def uni(a: float, b: float) -> torch.Tensor:
        return a + (b - a) * torch.rand(n, **kw)

    count = torch.randint(n_patches[0], n_patches[1] + 1, (n,), **kw)
    target = uni(lo, hi) * height * width * PATCH_INFLATION / count
    yy = torch.arange(height, device=device, dtype=torch.float32)[None, :, None]
    xx = torch.arange(width, device=device, dtype=torch.float32)[None, None, :]
    for j in range(n_patches[1]):
        active = (count > j)[:, None, None]
        aspect = torch.exp(uni(math.log(0.5), math.log(2.0)))
        rx, ry = torch.sqrt(target * aspect / math.pi), torch.sqrt(target / (math.pi * aspect))
        near_border = torch.rand(n, **kw) < 0.75
        side, along, off = torch.randint(0, 4, (n,), **kw), torch.rand(n, **kw), uni(0.0, 0.2)
        cx = torch.where(side == 0, off, torch.where(side == 1, 1 - off, along)) * width
        cy = torch.where(side == 2, off, torch.where(side == 3, 1 - off, along)) * height
        cx = torch.where(near_border, cx, torch.rand(n, **kw) * width)
        cy = torch.where(near_border, cy, torch.rand(n, **kw) * height)
        u = (xx - cx[:, None, None]) / rx[:, None, None]
        v = (yy - cy[:, None, None]) / ry[:, None, None]
        theta = torch.atan2(v, u)
        radius = torch.ones_like(u)
        for freq in (2, 3, 4):
            amp, phase = uni(0.0, 0.35) / (freq - 1), uni(0.0, 2.0 * math.pi)
            radius = radius + amp[:, None, None] * torch.sin(freq * theta + phase[:, None, None])
        out |= (u * u + v * v <= radius.clamp(min=0.4) ** 2) & active
    return out


PATCH_INFLATION = 1.5  # = depth_math._PATCH_INFLATION: a border patch loses area off the image, and patches overlap


def occlusion_mask(depth: torch.Tensor, fx_image: float, baseline_m: float, margin_px: float) -> torch.Tensor:
    """True on the strip at the left edge the right imager cannot see (``depth_math.occlusion_mask``)."""
    if margin_px < 0.0:
        raise ValueError(f"margin_px must be >= 0, got {margin_px}")
    d = depth.to(torch.float64)
    ok = _valid(d)
    band = fx_image * baseline_m / torch.where(ok, d, torch.ones_like(d)) + margin_px
    col = torch.arange(d.shape[-1], device=d.device, dtype=torch.float64)
    return ok & (col < band)


def apply_sensor_noise(
    depth: torch.Tensor,
    *,
    fx: float,
    baseline_m: float,
    disparity_px: float,
    subpixel_steps: int,
    dropout_1m: float,
    dropout_exp: float,
    noise_corr_px: float,
    occlusion_margin_px: float | None,
    shadow_max_width_px: int,
    near: float,
    far: float,
    sensor_width: int,
    generator: torch.Generator | None = None,
    dropout_scale=1.0,
    dead_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """What the sensor would report for a clean ``depth`` batch (steps 1-4 of the model; ``depth_math.apply_sensor_noise``).

    ``depth`` is (N, H, W) or (H, W) in metres, inf/NaN/0 meaning no reading. The result is float32 on the same device,
    0.0 where there is no reading. Every call draws new noise, from ``generator`` when given. ``dropout_scale`` is a number or
    a tensor of one per env (N,); ``sensor_width`` is the width the intrinsics are stated for; ``dead_mask`` (bool, the shape
    of ``depth``) is the large dead areas, which last for seconds so the caller holds them between frames.
    """
    if not far > near:
        raise ValueError(f"far ({far}) must be greater than near ({near})")
    if shadow_max_width_px < 0:
        raise ValueError(f"shadow_max_width_px must be >= 0, got {shadow_max_width_px}")
    if noise_corr_px < 0.0:
        raise ValueError(f"noise_corr_px must be >= 0, got {noise_corr_px}")
    if occlusion_margin_px is not None and occlusion_margin_px < 0.0:
        raise ValueError(f"occlusion_margin_px must be >= 0 (or None), got {occlusion_margin_px}")
    if sensor_width < 1:
        raise ValueError(f"sensor_width must be >= 1, got {sensor_width}")
    if dead_mask is not None and tuple(dead_mask.shape) != tuple(depth.shape):
        raise ValueError(f"dead_mask has shape {tuple(dead_mask.shape)}, the depth {tuple(depth.shape)}")
    z = clip_range(depth.to(torch.float64), near, far)
    if disparity_px > 0.0 or subpixel_steps > 0:
        fb = fx * baseline_m
        ok = z > 0
        d = torch.where(ok, fb / torch.where(ok, z, torch.ones_like(z)), torch.zeros_like(z))
        if disparity_px > 0.0:
            noise = smooth_noise(tuple(d.shape), noise_corr_px, generator, d.device) * disparity_px
            d = torch.where(d > 0, d + noise, torch.zeros_like(d))
        if subpixel_steps > 0:
            d = torch.where(d > 0, torch.round(d * subpixel_steps) / subpixel_steps, torch.zeros_like(d))
        pos = d > 0
        z = torch.where(pos, fb / torch.where(pos, d, torch.ones_like(d)), torch.zeros_like(d))
    holes = torch.zeros(z.shape, dtype=torch.bool, device=z.device)
    if shadow_max_width_px > 0:
        holes |= occlusion_shadow_mask(z, fx * z.shape[-1] / sensor_width, baseline_m, shadow_max_width_px)
    p = dropout_probability(z, dropout_1m, dropout_exp, dropout_scale)  # also validates dropout_1m / _exp / scale
    if dropout_1m > 0.0:
        holes |= speckle_mask(p, generator)
    if occlusion_margin_px is not None:
        holes |= occlusion_mask(z, fx * z.shape[-1] / sensor_width, baseline_m, occlusion_margin_px)
    if dead_mask is not None:
        holes |= dead_mask.to(z.device, torch.bool)
    z = torch.where(holes, torch.zeros_like(z), z)
    return clip_range(z, near, far).to(torch.float32)


class DepthStream:
    """Step 5: the real camera's frame rate and latency, per environment.

    Each control step the caller hands over the frame the sensor would produce *now* (``sensed``, already noisy). The
    sensor only captures every ``1/fps`` seconds, so in between it holds its last frame; and whatever it captured reaches
    the policy ``latency_ms`` later (a per-environment number of control steps, drawn at each reset, uniform in the range).
    A 60 Hz sensor against a 50 Hz control loop gives a new frame every step; slower sensors repeat frames.

    The first frame after a reset (and the very first call) seeds the whole history, so there is no stale frame from the
    previous episode and no start-up transient. ``random_phase`` staggers when each env's captures fall; tests turn it off.
    """

    def __init__(
        self,
        num_envs: int,
        height: int,
        width: int,
        *,
        dt: float,
        fps: float,
        latency_ms: tuple[float, float] | list[float],
        random_phase: bool = True,
        generator: torch.Generator | None = None,
        device: str | torch.device = "cpu",
    ):
        lo, hi = float(latency_ms[0]), float(latency_ms[1])
        if not 0.0 <= lo <= hi:
            raise ValueError(f"latency_ms must be [low, high] with 0 <= low <= high, got {latency_ms}")
        if not fps > 0.0 or not dt > 0.0:
            raise ValueError(f"fps and dt must be positive, got fps={fps}, dt={dt}")
        self.num_envs, self.dt, self.period = num_envs, dt, 1.0 / fps
        self._lo = int(round(lo / 1000.0 / dt))
        self._hi = int(round(hi / 1000.0 / dt))
        self._random_phase, self._generator, self._device = random_phase, generator, torch.device(device)
        slots = self._hi + 1
        self._ring = torch.zeros(num_envs, slots, height, width, device=self._device)
        self._held = torch.zeros(num_envs, height, width, device=self._device)
        self._since = torch.zeros(num_envs, device=self._device)
        self._seeded = torch.zeros(num_envs, dtype=torch.bool, device=self._device)
        self._head = 0
        self.latency_steps = torch.zeros(num_envs, dtype=torch.long, device=self._device)
        self._draw_latency(None)

    def _draw_latency(self, env_ids) -> None:
        ids = torch.arange(self.num_envs, device=self._device) if env_ids is None else env_ids.to(self._device)
        drawn = torch.randint(self._lo, self._hi + 1, (len(ids),), device=self._device, generator=self._generator)
        self.latency_steps[ids] = drawn

    def reset(self, env_ids=None) -> None:
        """New episode for ``env_ids`` (all when None): a new latency, and the history re-seeds at the next frame."""
        if env_ids is None:
            self._seeded.zero_()
        else:
            self._seeded[env_ids] = False
        self._draw_latency(env_ids)

    def step(self, sensed: torch.Tensor) -> torch.Tensor:
        """Advance one control step; returns the (N, H, W) frames the policy gets now."""
        sensed = sensed.to(self._device, torch.float32)
        was = self._seeded.clone()
        self._since += self.dt
        capture = was & (self._since >= self.period - 1e-6)
        self._since = torch.where(capture, torch.remainder(self._since, self.period), self._since)
        self._held = torch.where(capture[:, None, None], sensed, self._held)
        new = ~was
        if bool(new.any()):
            self._held[new] = sensed[new]
            self._ring[new] = sensed[new][:, None]  # every slot of the history is this first frame
            if self._random_phase:
                phase = torch.rand(int(new.sum()), device=self._device, generator=self._generator)
                self._since[new] = phase * self.period
            else:
                self._since[new] = 0.0
            self._seeded[new] = True
        slots = self._ring.shape[1]
        self._ring[:, self._head % slots] = self._held
        read = (self._head - self.latency_steps) % slots
        out = self._ring[torch.arange(self.num_envs, device=self._device), read]
        self._head += 1
        return out
