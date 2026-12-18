# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stereo-depth maths shared by training, the fit tool, sim2sim and deploy. NumPy only.

A stereo camera like the RealSense D435 measures *disparity* ``d = fx * B / z`` (pixels), and its error is nearly constant
in disparity, so in depth it grows with the square of distance: ``sigma_z = sigma_d * z**2 / (fx * B)``. Disparity is also
read out in sub-pixel steps, so far depth comes in discrete levels. Where the two images cannot be matched (depth edges,
plain far surfaces, the strip at the left edge the right imager cannot see) the sensor reports no reading.

Depth images here are z-depth in metres along the optical axis. **No reading is 0.0** everywhere (``INVALID``).
``fx`` is in pixels at the resolution the sensor's intrinsics are stated for, and ``disparity_px`` is the noise in
pixels at that same resolution (see src/common/sensors/d435_front.yaml).

:func:`apply_sensor_noise` is the whole model. The simulator has a torch twin of it (src/common/depth_math_torch.py);
a test holds the two to the same result.
"""

from __future__ import annotations

import numpy as np

INVALID = 0.0


def is_valid(depth: np.ndarray) -> np.ndarray:
    """True where a pixel has a reading: finite and positive."""
    d = np.asarray(depth)
    return np.isfinite(d) & (d > 0)


def disparity_from_depth(depth: np.ndarray, fx: float, baseline_m: float) -> np.ndarray:
    """Disparity in pixels for each valid pixel; 0 where there is no reading."""
    d = np.asarray(depth, dtype=np.float64)
    ok = is_valid(d)
    return np.where(ok, fx * baseline_m / np.where(ok, d, 1.0), 0.0)


def depth_from_disparity(disparity: np.ndarray, fx: float, baseline_m: float) -> np.ndarray:
    """Depth in metres for each positive disparity; ``INVALID`` where the disparity is not positive."""
    disp = np.asarray(disparity, dtype=np.float64)
    ok = np.isfinite(disp) & (disp > 0)
    return np.where(ok, fx * baseline_m / np.where(ok, disp, 1.0), INVALID)


def axial_sigma(depth, disparity_px: float, fx: float, baseline_m: float):
    """Standard deviation of the depth error at ``depth`` metres, for ``disparity_px`` of disparity noise."""
    return disparity_px * np.asarray(depth, dtype=np.float64) ** 2 / (fx * baseline_m)


def quantize_disparity(disparity: np.ndarray, steps: int) -> np.ndarray:
    """Round disparity to ``1 / steps`` of a pixel (the sensor's sub-pixel resolution)."""
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    return np.round(np.asarray(disparity, dtype=np.float64) * steps) / steps


def clip_range(depth: np.ndarray, near: float, far: float) -> np.ndarray:
    """A copy with ``INVALID`` wherever the depth is outside ``[near, far]`` or already has no reading."""
    d = np.asarray(depth, dtype=np.float64)
    keep = is_valid(d) & (d >= near) & (d <= far)
    return np.where(keep, d, INVALID)


def occlusion_shadow_mask(
    depth: np.ndarray, fx_image: float, baseline_m: float, max_width_px: int, min_jump_px: float = 1.0
) -> np.ndarray:
    """True on the far pixels a nearer surface hides from the right imager (the "shadow" beside an object).

    Depth is matched between the left image and the right one, displaced to the right. A pixel of a near surface appears
    ``fx * B / z_near`` pixels further left in the right image than in the left, so it covers the background that lies
    ``disparity_near - disparity_far`` pixels to the LEFT of the near surface's left edge: those background pixels are in
    the left image but not in the right, and get no reading. In a row, wherever a pixel is nearer than its left
    neighbour by at least ``min_jump_px`` of disparity, the far pixels to its left, as many as that disparity jump (rounded
    up, at most ``max_width_px``), are marked; pixels not behind it (another near object) are left alone. Disparities
    are in pixels of the image being processed (``fx_image = fx * width / sensor_width``). A floor ramp or a small step
    never reaches ``min_jump_px``. Pixels with no reading are neither compared nor marked. ``max_width_px = 0`` turns it off.
    (H, W) or (N, H, W).
    """
    if max_width_px < 0:
        raise ValueError(f"max_width_px must be >= 0, got {max_width_px}")
    d = np.asarray(depth, dtype=np.float64)
    out = np.zeros(d.shape, dtype=bool)
    if max_width_px == 0 or d.shape[-1] < 2:
        return out
    ok = is_valid(d)
    disp = np.where(ok, fx_image * baseline_m / np.where(ok, d, 1.0), 0.0)
    near = disp[..., 1:]  # the right pixel of each neighbouring pair
    jump = np.where(ok[..., :-1] & ok[..., 1:], near - disp[..., :-1], 0.0)
    width = np.where(jump >= min_jump_px, np.minimum(np.ceil(jump - 1e-9), max_width_px), 0).astype(np.int64)
    n = d.shape[-1] - 1
    for k in range(int(width.max()) if width.size else 0):
        behind = ok[..., : n - k] & (disp[..., : n - k] < near[..., k:])
        out[..., : n - k] |= (width[..., k:] > k) & behind
    return out


def dropout_probability(depth, dropout_1m: float, dropout_exp: float, scale=1.0) -> np.ndarray:
    """Chance that a pixel at ``depth`` metres has no reading: ``scale * dropout_1m * (depth / 1 m) ** dropout_exp``, from 0 to 1.

    Stereo matching gets weaker with distance (the disparity shrinks), so the floor in front of the robot is almost fully
    visible and the far floor is not: on a concrete floor about 12% of pixels are missing at 1 m and over 60% at 1.8 m.
    ``scale`` stretches the whole curve (1 = the floor the numbers were fitted on); it is a number, or one per env
    (shape (N,)) for a batch (N, H, W). Pixels that already have no reading get 0 (there is nothing to drop).
    """
    if not 0.0 <= dropout_1m <= 1.0:
        raise ValueError(f"dropout_1m must be in [0, 1], got {dropout_1m}")
    if dropout_exp < 0.0:
        raise ValueError(f"dropout_exp must be >= 0, got {dropout_exp}")
    d = np.asarray(depth, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    if np.any(scale < 0.0):
        raise ValueError(f"dropout scale must be >= 0, got {scale}")
    if scale.ndim == 1:
        if d.ndim != 3 or scale.shape[0] != d.shape[0]:
            raise ValueError(f"a per-env dropout scale of shape {scale.shape} needs a depth batch (N, H, W) with N={scale.shape[0]}")
        scale = scale[:, None, None]
    ok = is_valid(d)
    p = scale * dropout_1m * np.where(ok, d, 1.0) ** dropout_exp
    return np.where(ok, np.clip(p, 0.0, 1.0), 0.0)


def speckle_mask(prob: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random holes: each pixel is a hole with its own probability ``prob``, independently of its neighbours.

    A real D435 on a plain floor loses a few single pixels (82% of its small holes are one pixel at 106x60) and nothing
    else at random; the big dead areas of a real image are a different thing (:func:`dead_patch_mask`). ``prob`` is (H, W)
    or (N, H, W); every call draws a new pattern.
    """
    prob = np.asarray(prob, dtype=np.float64)
    return rng.random(prob.shape) < prob


def smooth_noise(shape: tuple[int, ...], sigma_px: float, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean, unit-variance Gaussian noise whose neighbouring pixels are correlated: white noise blurred by a Gaussian
    of ``sigma_px`` pixels and scaled back to unit spread, so ``disparity_px * smooth_noise(...)`` still has ``disparity_px``
    of error per pixel. ``shape`` is (..., H, W); each image is blurred on its own.

    Stereo matching errors are blotchy, not grainy: on a real D435 floor the depth error is still 0.58 correlated 2 policy
    pixels (9 sensor pixels) away. The white noise is generated with ``ceil(3 * sigma_px)`` extra pixels on every side and
    only the valid part of the blur is kept, so the edges of the image have the same spread as the middle. ``sigma_px = 0``
    is plain independent noise. Its autocorrelation at a lag of ``k`` pixels is ``exp(-k**2 / (4 * sigma_px**2))``.
    """
    if sigma_px < 0.0:
        raise ValueError(f"sigma_px must be >= 0, got {sigma_px}")
    if sigma_px == 0.0:
        return rng.normal(0.0, 1.0, shape)
    r = int(np.ceil(3.0 * sigma_px))
    taps = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_px) ** 2)
    taps /= np.sqrt((taps**2).sum())  # unit-variance output for unit-variance input
    h, w = shape[-2:]
    x = rng.normal(0.0, 1.0, (*shape[:-2], h + 2 * r, w + 2 * r))
    cols = sum(t * x[..., :, i : i + w] for i, t in enumerate(taps))
    return sum(t * cols[..., i : i + h, :] for i, t in enumerate(taps))


def dead_patch_mask(
    height: int,
    width: int,
    rng: np.random.Generator,
    *,
    coverage: tuple[float, float] = (0.05, 0.30),
    n_patches: tuple[int, int] = (1, 3),
) -> np.ndarray:
    """One image of large dead areas: ``n_patches`` smooth-edged irregular regions with no reading, together covering about
    ``coverage`` of the image. True = no reading.

    A real recording of a concrete floor has them: areas of tens of pixels across, with smooth outlines, most touching the
    image border (glare on the shiny floor, or something close to the lens), a median 19% of the in-range image. They are
    not random dropout, and not a function of distance, so they are a separate layer. Each patch is an ellipse of random
    aspect whose outline is wobbled by a few low-frequency waves; three in four are centred near an image border. The
    stated coverage is the target: patches overlap and run off the image, so the covered share varies around it.
    """
    lo, hi = coverage
    if not 0.0 <= lo <= hi <= 1.0:
        raise ValueError(f"coverage must be 0 <= low <= high <= 1, got {coverage}")
    if not 1 <= n_patches[0] <= n_patches[1]:
        raise ValueError(f"n_patches must be 1 <= low <= high, got {n_patches}")
    k = int(rng.integers(n_patches[0], n_patches[1] + 1))
    target = rng.uniform(lo, hi) * height * width * _PATCH_INFLATION / k
    yy, xx = np.mgrid[0:height, 0:width]
    out = np.zeros((height, width), dtype=bool)
    for _ in range(k):
        aspect = np.exp(rng.uniform(np.log(0.5), np.log(2.0)))
        rx, ry = np.sqrt(target * aspect / np.pi), np.sqrt(target / (np.pi * aspect))
        if rng.random() < 0.75:  # near one of the four borders
            side, along, off = int(rng.integers(0, 4)), rng.random(), rng.uniform(0.0, 0.2)
            cx = (off if side == 0 else 1 - off if side == 1 else along) * width
            cy = (off if side == 2 else 1 - off if side == 3 else along) * height
        else:
            cx, cy = rng.random() * width, rng.random() * height
        u, v = (xx - cx) / rx, (yy - cy) / ry
        theta = np.arctan2(v, u)
        radius = np.ones_like(u)
        for freq in (2, 3, 4):
            radius += rng.uniform(0.0, 0.35) / (freq - 1) * np.sin(freq * theta + rng.uniform(0.0, 2.0 * np.pi))
        out |= u * u + v * v <= np.maximum(radius, 0.4) ** 2
    return out


# a patch centred near a border loses part of its area off the image and patches overlap: ask for a bit more
_PATCH_INFLATION = 1.5


def occlusion_mask(depth: np.ndarray, fx_image: float, baseline_m: float, margin_px: float) -> np.ndarray:
    """True on the strip at the left edge the right imager cannot see.

    Depth comes from matching a pixel of the left image to one ``d = fx * B / z`` pixels further left in the right image;
    for the first ``d`` columns that match falls off the right image, so they have no reading, and the nearer the surface
    the wider the strip. ``margin_px`` is the extra strip a real D435 shows (the matching window and its borders). All in
    pixels of the image being processed, so ``fx_image`` is the focal length at *that* resolution
    (``fx * width / sensor_width``). Pixels that already have no reading are not marked. (H, W) or (N, H, W).
    """
    if margin_px < 0.0:
        raise ValueError(f"margin_px must be >= 0, got {margin_px}")
    d = np.asarray(depth, dtype=np.float64)
    ok = is_valid(d)
    band = fx_image * baseline_m / np.where(ok, d, 1.0) + margin_px
    col = np.arange(d.shape[-1])
    return ok & (col < band)


def resize_nearest(depth: np.ndarray, height: int, width: int) -> np.ndarray:
    """Nearest-neighbour resize of (H, W) or (N, H, W) to (height, width), sampling pixel centres. Nearest, because
    averaging a surface with a hole would invent a depth that no pixel measured."""
    d = np.asarray(depth)
    h, w = d.shape[-2:]
    rows = np.minimum(((np.arange(height) + 0.5) * h / height).astype(int), h - 1)
    cols = np.minimum(((np.arange(width) + 0.5) * w / width).astype(int), w - 1)
    return d[..., rows[:, None], cols[None, :]].copy()


def apply_sensor_noise(
    depth: np.ndarray,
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
    rng: np.random.Generator,
    sensor_width: int,
    dropout_scale=1.0,
    dead_mask: np.ndarray | None = None,
) -> np.ndarray:
    """One frame of what the sensor would report for a clean ``depth`` image (steps 1-4 of the model).

    1. pixels outside ``[near, far]`` have no reading;
    2. disparity-domain noise of ``disparity_px`` (so depth error grows with distance squared), blotchy rather than grainy
       (:func:`smooth_noise`, neighbours correlated over ``noise_corr_px`` pixels; 0 = independent), then quantization to
       ``1 / subpixel_steps`` of a pixel (0 turns quantization off);
    3. holes: the shadow a near surface casts on the background beside it (:func:`occlusion_shadow_mask`, at most
       ``shadow_max_width_px`` wide; 0 turns it off), random single-pixel dropout whose chance rises with distance
       (:func:`dropout_probability`, :func:`speckle_mask`; ``dropout_1m = 0`` turns it off), the strip at the left edge the
       right imager cannot see (:func:`occlusion_mask`; ``None`` turns it off), and ``dead_mask``, the large dead areas of
       :func:`dead_patch_mask` (the caller owns them, because they last for seconds, not one frame; ``None`` = none);
    4. the range again, because noise can push a pixel just outside it.

    ``fx`` and ``baseline_m`` give the metric noise at the sensor's resolution; ``sensor_width`` is the width the intrinsics are
    stated for, so the image's own focal length for the occlusion strip is ``fx * width / sensor_width``. ``dropout_scale`` is
    a number or one per env (N,) for a batch; ``dead_mask`` has the shape of ``depth``. Works on (H, W) or (N, H, W). Every
    frame draws new noise from ``rng``.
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
    if dead_mask is not None and np.shape(dead_mask) != np.shape(depth):
        raise ValueError(f"dead_mask has shape {np.shape(dead_mask)}, the depth {np.shape(depth)}")
    z = clip_range(depth, near, far)
    if disparity_px > 0.0 or subpixel_steps > 0:
        d = disparity_from_depth(z, fx, baseline_m)
        if disparity_px > 0.0:
            d = np.where(d > 0, d + disparity_px * smooth_noise(d.shape, noise_corr_px, rng), 0.0)
        if subpixel_steps > 0:
            d = np.where(d > 0, quantize_disparity(d, subpixel_steps), 0.0)
        z = depth_from_disparity(d, fx, baseline_m)
    holes = np.zeros(z.shape, dtype=bool)
    if shadow_max_width_px > 0:
        holes |= occlusion_shadow_mask(z, fx * z.shape[-1] / sensor_width, baseline_m, shadow_max_width_px)
    p = dropout_probability(z, dropout_1m, dropout_exp, dropout_scale)  # also validates dropout_1m / _exp / scale
    if p.any():
        holes |= speckle_mask(p, rng)
    if occlusion_margin_px is not None:
        holes |= occlusion_mask(z, fx * z.shape[-1] / sensor_width, baseline_m, occlusion_margin_px)
    if dead_mask is not None:
        holes |= np.asarray(dead_mask, dtype=bool)
    z = np.where(holes, INVALID, z)
    return clip_range(z, near, far)
