# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure a real depth camera's noise from recorded depth images, in the terms of ``depth_math``. NumPy only.

The inverse of :func:`depth_math.apply_sensor_noise`: given depth frames in metres (0 = no reading), estimate

- the disparity noise ``disparity_px`` from how scatter grows with distance, either against a fitted plane (one frame of a
  floor or wall) or over time (a static camera, many frames);
- ``subpixel_steps`` from the lattice that disparity values fall on;
- on a floor or wall plane, the distance-dependent dropout of the small holes and the strip at the left edge the right
  imager cannot see (:func:`floor_hole_fit`: ``dropout_1m``, ``dropout_exp``, ``occlusion_margin_px``), with the large dead
  areas that a real image also has counted on their own, not as dropout;
- how far apart two pixels' depth errors still agree (:func:`fit_noise_correlation`: ``noise_corr_px``).

src/deploy/tools/fit_depth_noise.py is the command line around this. Tests make images with known parameters and check
they come back.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import depth_math as dm

# Shared by every table, so tables from different frames line up bin by bin and can be merged.
BIN_EDGES = np.geomspace(0.25, 12.0, 26)
_MIN_BIN_PIXELS = 200


class FitError(ValueError):
    """The images do not contain what this fit needs."""


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray  # unit vector in the camera frame (x forward, y left, z up)
    offset: float  # points p on the plane satisfy normal . p == offset
    inlier_fraction: float  # of the valid pixels


def _rays(k: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """(H, W, 3) ray through each pixel centre, scaled so a point at z-depth ``z`` is ``z * ray``."""
    h, w = shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    return np.stack([np.ones_like(u), -(u - k[0, 2]) / k[0, 0], -(v - k[1, 2]) / k[1, 1]], axis=-1)


def plane_depth(plane: Plane, k: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The z-depth image the plane would give; NaN for rays that do not meet it in front of the camera."""
    along = _rays(k, shape) @ plane.normal
    with np.errstate(divide="ignore", invalid="ignore"):
        z = plane.offset / along
    return np.where(np.isfinite(z) & (z > 0), z, np.nan)


def fit_plane(
    depth: np.ndarray, k: np.ndarray, *, tol_rel: float = 0.02, trials: int = 400, min_inliers: float = 0.2, seed: int = 0
) -> Plane:
    """The dominant plane in one depth image (RANSAC, then least squares on its inliers).

    A pixel is an inlier when its depth is within ``tol_rel`` of the plane's, a relative tolerance because stereo error
    grows with distance. Raises FitError when fewer than ``min_inliers`` of the valid pixels agree on a plane.
    """
    d = np.asarray(depth, dtype=np.float64)
    rays = _rays(k, d.shape)
    ok = dm.is_valid(d)
    if ok.sum() < 100:
        raise FitError("too few valid pixels to fit a plane")
    pts = (rays * d[..., None])[ok]
    z = d[ok]
    r = rays[ok]
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(pts), size=min(len(pts), 20000), replace=False)

    def inliers(n: np.ndarray, c: float, idx=slice(None)) -> np.ndarray:
        along = r[idx] @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            zp = c / along
        return np.isfinite(zp) & (zp > 0) & (np.abs(z[idx] - zp) < tol_rel * z[idx])

    best, best_count = None, 0
    for _ in range(trials):
        a, b, c3 = pts[rng.choice(len(pts), size=3, replace=False)]
        n = np.cross(b - a, c3 - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        count = int(inliers(n, float(n @ a), sample).sum())
        if count > best_count:
            best, best_count = (n, float(n @ a)), count
    if best is None:
        raise FitError("no plane found")
    n, c = best
    for _ in range(3):  # least squares on the inliers, then re-select them
        mask = inliers(n, c)
        if mask.sum() < 3:
            raise FitError("no plane found")
        p = pts[mask]
        centre = p.mean(axis=0)
        n = np.linalg.svd(p - centre, full_matrices=False)[2][-1]
        c = float(n @ centre)
    frac = float(inliers(n, c).mean())
    if frac < min_inliers:
        raise FitError(f"no plane: only {frac:.0%} of the valid pixels lie on the best one (need {min_inliers:.0%})")
    return Plane(n, c, frac)


def _empty_table() -> dict:
    mid = np.sqrt(BIN_EDGES[:-1] * BIN_EDGES[1:])
    return {"z": mid, "sigma": np.zeros_like(mid), "n": np.zeros(len(mid), dtype=int)}


def _mad_sigma(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def sigma_vs_depth_from_plane(depth: np.ndarray, k: np.ndarray, *, z_max: float = 4.0, window_rel: float = 0.25) -> dict:
    """Scatter of depth about a plane fitted to this one frame, per depth bin (robust: median absolute deviation).

    ``z_max`` keeps to where the error is small next to the distance. ``window_rel`` drops pixels that are plainly not
    on the plane (other objects) before the bins are measured.
    """
    d = np.asarray(depth, dtype=np.float64)
    plane = fit_plane(d, k)
    zp = plane_depth(plane, k, d.shape)
    res = d - zp
    keep = dm.is_valid(d) & np.isfinite(zp) & (zp <= z_max) & (np.abs(res) < window_rel * zp)
    table = _empty_table()
    which = np.digitize(zp[keep], BIN_EDGES) - 1
    for i in range(len(table["z"])):
        sel = res[keep][which == i]
        if len(sel) >= _MIN_BIN_PIXELS:
            table["sigma"][i], table["n"][i] = _mad_sigma(sel), len(sel)
    return table


def sigma_vs_depth_from_frames(frames: np.ndarray, *, min_valid: float = 0.9) -> dict:
    """Per-pixel scatter over time of a static scene, per depth bin. ``frames`` is (N, H, W), metres, 0 = no reading.

    Only pixels with a reading in at least ``min_valid`` of the frames count.
    """
    f = np.asarray(frames, dtype=np.float64)
    if f.ndim != 3 or len(f) < 3:
        raise FitError("temporal noise needs at least 3 frames (N, H, W) from a camera that does not move")
    valid = dm.is_valid(f)
    n = valid.sum(axis=0)
    ok = n >= max(3, min_valid * len(f))
    cnt = np.maximum(n, 1)
    mean = np.where(valid, f, 0.0).sum(axis=0) / cnt
    var = (np.where(valid, f - mean, 0.0) ** 2).sum(axis=0) / np.maximum(n - 1, 1)
    table = _empty_table()
    which = np.digitize(mean[ok], BIN_EDGES) - 1
    for i in range(len(table["z"])):
        sel = var[ok][which == i]
        if len(sel) >= 50:
            table["sigma"][i], table["n"][i] = float(np.sqrt(sel.mean())), len(sel)
    return table


def merge_sigma_tables(tables: list[dict]) -> dict:
    """Pool tables made with the shared bins: sigma squared is averaged weighted by the pixel counts."""
    out = _empty_table()
    n = sum(t["n"] for t in tables).astype(float)
    pooled = sum(t["n"] * t["sigma"] ** 2 for t in tables)
    out["n"] = n.astype(int)
    out["sigma"] = np.sqrt(np.where(n > 0, pooled / np.maximum(n, 1), 0.0))
    return out


def fit_disparity_noise(table: dict, fx: float, baseline_m: float) -> float:
    """``disparity_px`` from a sigma table: the slope of sigma against z**2 / (fx * baseline), through the origin."""
    use = table["n"] > 0
    if not use.any():
        raise FitError("the sigma table is empty")
    g = table["z"][use] ** 2 / (fx * baseline_m)
    w = table["n"][use].astype(float)
    return float((w * g * table["sigma"][use]).sum() / (w * g * g).sum())


def estimate_subpixel_steps(
    frames, fx: float, baseline_m: float, *, z_min: float = 1.5, z_max: float = 8.0, threshold: float = 0.5,
    margin: float = 0.3,
    candidates: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128),
) -> int:
    """The number of disparity steps per pixel (0 if the disparity is not quantized), from the lattice it lies on.

    If disparity comes in steps of 1/S pixel, then exp(2 pi i S d) is the same for every pixel, so its mean has length
    near 1; for any S that does not divide the lattice it averages out. The smallest such S is the answer. Far depth only:
    near the camera one millimetre of depth is already more than a step.

    A narrow spread of disparities (a flat wall at one distance) also gives a long mean at small S, which is not a
    lattice. A lattice stands out against nearby S that it does not divide, a narrow spread does not, so a candidate must
    beat S * 1.37 by ``margin``.
    """
    z = np.concatenate([np.asarray(f, dtype=np.float64).ravel() for f in frames]) if not isinstance(frames, np.ndarray) \
        else frames.astype(np.float64).ravel()
    z = z[dm.is_valid(z) & (z >= z_min) & (z <= z_max)]
    if len(z) < 5000:
        raise FitError(f"only {len(z)} pixels between {z_min} and {z_max} m; the quantization needs far depth")
    d = fx * baseline_m / z

    def length(s: float) -> float:
        return float(abs(np.exp(2j * np.pi * s * d).mean()))

    for s in candidates:
        if length(s) >= threshold and length(s) - length(s * 1.37) >= margin:
            return int(s)
    return 0


def _shadow_holes(small: np.ndarray, hole: np.ndarray, rel: float = 0.15) -> np.ndarray:
    """The hole regions that touch a depth edge: the shadow a nearer object casts on what is behind it, not floor dropout.

    A depth edge is a pair of neighbouring pixels, both with a reading, that differ by more than ``rel`` of the nearer one
    (a floor seen at a grazing angle changes by far less per pixel). A connected hole region (8-neighbours) within one pixel
    of such an edge is a shadow; the whole region goes, because it is as wide as the disparity jump."""
    from scipy import ndimage

    ok = dm.is_valid(small)
    edge = np.zeros(small.shape, dtype=bool)
    for axis in (0, 1):
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        jump = ok[a] & ok[b] & (np.abs(small[a] - small[b]) > rel * np.minimum(small[a], small[b]))
        edge[a] |= jump
        edge[b] |= jump
    touching = ndimage.binary_dilation(edge, structure=np.ones((3, 3)))
    lab, n = ndimage.label(hole, structure=np.ones((3, 3)))
    if not n:
        return np.zeros(small.shape, dtype=bool)
    bad = np.unique(lab[touching & hole])
    return np.isin(lab, bad[bad > 0])


def _native_strip_margin(frame: np.ndarray, fx: float, baseline_m: float) -> float | None:
    """The extra left-edge strip with no reading beyond the geometric ``fx * B / z``, in native pixels, from one frame.

    In each row, data cannot start before column ``fx * B / z``; where it starts later than that the surplus is the margin
    (dropout can only push it further right, so the median over rows is a fair estimate where dropout is rare, i.e. near
    surfaces). The first column is an integer, the true edge is not, so a half pixel is taken off. ``None`` when too few
    rows have a solid start on a near surface.
    """
    valid = dm.is_valid(frame)
    solid = valid.copy()
    solid[:, :-1] &= valid[:, 1:]
    solid[:, :-2] &= valid[:, 2:]
    solid[:, -2:] = False
    has = solid.any(axis=1)
    c0 = np.argmax(solid, axis=1)
    rows = np.arange(frame.shape[0])
    z0 = frame[rows, c0]
    use = has & (z0 >= 0.3) & (z0 <= 1.2)
    if use.sum() < 20:
        return None
    return float(np.median(c0[use] - fx * baseline_m / z0[use]) - 0.5)


def floor_hole_fit(
    frames: np.ndarray, k: np.ndarray, *, near: float, far: float, image_size: tuple[int, int], baseline_m: float,
    max_frames: int = 60, min_inliers: float = 0.35, seed: int = 0, fit_min_z: float = 0.95, speckle_max_px: int = 100,
) -> dict:
    """Fit the single-pixel dropout curve and the left-strip margin of ``depth_math.apply_sensor_noise`` to frames of a floor
    (or wall): any surface that fills a good part of the image as one plane, and report the large dead areas on their own.

    ``frames`` is (N, H, W) at the sensor's native size, metres, 0 = no reading; ``k`` its 3x3 intrinsics. Per frame the
    dominant plane is fitted, which says where the surface is at the policy image size (``image_size`` = (H, W)). Every
    missing pixel is then told apart by the size of the connected hole it belongs to **at the sensor's resolution**: a hole
    of at most ``speckle_max_px`` pixels is random dropout (speckle); a larger one is a dead area. A real concrete floor has
    both and they are unrelated: speckle is 0.1-2% of the floor and rises with distance, the dead areas are a median 19% of
    the image, smooth-edged, mostly at the border, and not a function of distance. Fitting one curve to both (an earlier
    version did) gives 10-30 times too much random dropout.

    - ``occlusion_margin_px``: from where each row's data starts, see :func:`_native_strip_margin`; the pixels the strip
      covers are left out of everything below, or it would be counted twice;
    - ``dropout_1m`` and ``dropout_exp``: the speckle fraction in distance bins, fitted as ``p = dropout_1m * z ** dropout_exp``
      by weighted least squares on the logs, over the bins that are neither empty nor saturated and that start at or beyond
      ``fit_min_z`` (judged on the bin's near edge, so a bin that straddles the limit stays out): very close floor loses pixels
      to grazing and saturation, a bump a power law cannot follow, and the far floor is what the policy relies on (the near
      bins stay in ``bins``, so the bump is still reported). The pixels of dead areas are in neither the numerator nor the
      denominator;
    - the dead areas, reported but not fitted: ``patch_coverage_median`` / ``patch_coverage_p90`` (their share of the in-range
      surface per frame), ``patch_frame_share`` (frames with more than 2% of it dead) and ``bins["large"]`` (the share by distance);
    - ``single_px_share``: the share of speckle holes that are one pixel at the policy image size, real against
      ``model_single_px_share`` from the fitted curve, so you can see the model's holes are the right size.

    Returns those, plus ``occlusion_margin_native_px``, ``hole_fraction`` (the speckle share), ``frames_used`` and ``bins``
    (``z``, ``real``, ``model``, ``n``, ``large`` per distance bin). Raises :class:`FitError` without a usable floor.
    """
    from scipy import ndimage

    f = np.asarray(frames)  # converted frame by frame: a recording is thousands of native frames
    n_frames, native_h, native_w = f.shape
    img_h, img_w = image_size
    sx, sy = img_w / native_w, img_h / native_h
    ks = np.array(k, dtype=np.float64)
    ks[0] *= sx
    ks[1] *= sy
    fx_img = float(k[0, 0]) * sx
    picks = np.unique(np.linspace(0, n_frames - 1, min(n_frames, max_frames)).astype(int))

    samples, margins = [], []
    for i in picks:
        frame = f[i].astype(np.float64)
        try:
            plane = fit_plane(frame, k, tol_rel=0.03, seed=seed)
        except FitError:
            continue
        if plane.inlier_fraction < min_inliers:
            continue
        clean = plane_depth(plane, ks, image_size)
        region = np.isfinite(clean) & (clean >= near) & (clean <= far)
        if region.sum() < 200:
            continue
        missing = ~dm.is_valid(frame)
        labels, _ = ndimage.label(missing)
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        large_native = sizes[labels] > speckle_max_px
        small = dm.resize_nearest(frame, img_h, img_w)
        speckle = dm.resize_nearest(missing & ~large_native, img_h, img_w)
        large = dm.resize_nearest(large_native, img_h, img_w)
        hole = speckle & region
        region = region & ~_shadow_holes(small, hole)
        on_plane = dm.is_valid(small) & (np.abs(small - np.nan_to_num(clean)) < 0.1 * np.nan_to_num(clean))
        samples.append((np.nan_to_num(clean), hole & region, region & (hole | on_plane), large & region, region))
        m = _native_strip_margin(frame, float(k[0, 0]), baseline_m)
        if m is not None:
            margins.append(m)
    if len(samples) < 5:
        raise FitError(f"only {len(samples)} of {len(picks)} frames have a floor/wall plane to measure holes on; need 5")
    margin_native = max(0.0, float(np.median(margins))) if margins else 0.0
    margin = margin_native * sx

    cols = np.arange(img_w)
    clean_s = np.stack([c for c, _, _, _, _ in samples])
    band = fx_img * baseline_m / np.where(clean_s > 0, clean_s, 1.0) + margin
    beyond_strip = cols >= band  # the strip is geometry, not dropout
    hole_s = np.stack([h for _, h, _, _, _ in samples]) & beyond_strip
    usable_s = np.stack([u for _, _, u, _, _ in samples]) & beyond_strip
    large_s = np.stack([g for _, _, _, g, _ in samples]) & beyond_strip
    region_s = np.stack([r for _, _, _, _, r in samples]) & beyond_strip
    hole_s &= usable_s
    z_all, hole_all = clean_s[usable_s], hole_s[usable_s]
    fraction = float(hole_all.mean()) if hole_all.size else 0.0
    result = {"occlusion_margin_native_px": margin_native, "occlusion_margin_px": margin, "hole_fraction": fraction,
              "frames_used": len(samples)}

    cover = large_s.sum(axis=(1, 2)) / np.maximum(region_s.sum(axis=(1, 2)), 1)
    result.update(patch_coverage_median=float(np.median(cover)), patch_coverage_p90=float(np.percentile(cover, 90)),
                  patch_frame_share=float((cover > 0.02).mean()))

    edges = np.geomspace(near, far, 9)
    which = np.digitize(z_all, edges) - 1
    which_region = np.digitize(clean_s[region_s], edges) - 1
    large_region = large_s[region_s]
    bz, bf, bn, blo, bl = [], [], [], [], []
    for b in range(len(edges) - 1):
        sel = which == b
        if sel.sum() >= 300:
            blo.append(float(edges[b]))
            bz.append(float(z_all[sel].mean()))
            bf.append(float(hole_all[sel].mean()))
            bn.append(int(sel.sum()))
            in_bin = which_region == b
            bl.append(float(large_region[in_bin].mean()) if in_bin.any() else 0.0)
    bz, bf, bn, blo = np.array(bz), np.array(bf), np.array(bn), np.array(blo)

    if fraction < 0.0005:  # no dropout to speak of
        result.update(dropout_1m=0.0, dropout_exp=0.0, single_px_share=1.0, model_single_px_share=1.0)
        result["bins"] = {"z": bz.tolist(), "real": bf.tolist(), "model": [0.0] * len(bz), "n": bn.tolist(), "large": bl}
        return result
    fit = (bf > 0.0005) & (bf < 0.97) & (blo >= fit_min_z)
    if fit.sum() < 3:
        raise FitError(
            f"only {int(fit.sum())} distance bins have a measurable dropout rate; the floor needs to span a range of distances"
        )
    w = bn[fit] * bf[fit] / (1.0 - bf[fit])  # inverse variance of log(fraction), binomial
    x, y = np.log(bz[fit]), np.log(bf[fit])
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    exp = float((w * (x - xm) * (y - ym)).sum() / (w * (x - xm) ** 2).sum())
    d1 = float(np.exp(ym - exp * xm))
    if d1 > 1.0:
        raise FitError(f"the fitted dropout at 1 m is {d1:.2f}, more than 1: the data do not follow a power law in depth")
    exp = max(exp, 0.0)
    result.update(dropout_1m=d1, dropout_exp=exp)
    result["bins"] = {"z": bz.tolist(), "real": bf.tolist(), "model": np.clip(d1 * bz**exp, 0, 1).tolist(),
                      "n": bn.tolist(), "large": bl}

    # are the model's holes the real size? the share of speckle holes that are single pixels at the policy image size
    def single_share(mask: np.ndarray) -> float:
        counts = np.concatenate([np.bincount(ndimage.label(m, structure=np.ones((3, 3)))[0].ravel())[1:] for m in mask])
        return float((counts == 1).mean()) if counts.size else 1.0

    sim_rng = np.random.default_rng(seed + 1)
    prob = dm.dropout_probability(clean_s, d1, exp)
    model_hole = dm.speckle_mask(prob, sim_rng) & usable_s
    result.update(single_px_share=single_share(hole_s), model_single_px_share=single_share(model_hole))
    return result


def fit_noise_correlation(
    frames: np.ndarray, k: np.ndarray, *, baseline_m: float, image_size: tuple[int, int], max_frames: int = 40,
    min_inliers: float = 0.35, seed: int = 0, lags_native: tuple[int, ...] = (2, 4, 6, 9, 14), z_range: tuple[float, float] = (0.6, 2.0),
) -> dict:
    """``noise_corr_px`` from the scatter about a fitted plane: how far apart two pixels' depth errors still agree.

    Real stereo depth error is blotchy: on a concrete floor it is still 0.58 correlated 9 sensor pixels away. Per frame the
    disparity error of the pixels on the dominant plane (within 5% of it, between ``z_range`` metres) is taken, a quadratic
    trend is removed (the plane is only fitted, and the camera is not perfectly flat), and its autocorrelation is measured
    along rows and along columns at ``lags_native`` sensor pixels, median over frames. ``depth_math.smooth_noise`` with
    ``sigma`` policy pixels has autocorrelation ``exp(-lag**2 / (4 * sigma**2))`` at a lag of ``lag`` policy pixels, so
    ``noise_corr_px`` is the sigma that fits the measured values best (least squares over the lags, both directions;
    a lag in sensor pixels is ``image / sensor`` policy pixels in that direction).

    Returns ``noise_corr_px``, ``lags_native``, ``real_h``, ``real_v``, ``real`` (their mean), ``model``, ``disparity_std_native_px``
    (the spread of the error per pixel, trend removed) and ``frames_used``. Raises :class:`FitError` without a usable plane.
    """
    f = np.asarray(frames)
    n_frames, native_h, native_w = f.shape
    sx, sy = image_size[1] / native_w, image_size[0] / native_h
    fb = float(k[0, 0]) * baseline_m
    picks = np.unique(np.linspace(0, n_frames - 1, min(n_frames, max_frames)).astype(int))
    yy, xx = np.mgrid[0:native_h, 0:native_w]
    u, v = xx / native_w - 0.5, yy / native_h - 0.5
    per_h, per_v, spread = [], [], []
    for i in picks:
        frame = f[i].astype(np.float64)
        try:
            plane = fit_plane(frame, k, tol_rel=0.03, seed=seed)
        except FitError:
            continue
        if plane.inlier_fraction < min_inliers:
            continue
        clean = plane_depth(plane, k, (native_h, native_w))
        c = np.nan_to_num(clean)
        ok = dm.is_valid(frame) & (c > z_range[0]) & (c < z_range[1]) & (np.abs(frame - c) < 0.05 * c)
        if ok.sum() < 2000:
            continue
        err = np.where(ok, fb / np.where(ok, frame, 1.0) - fb / np.where(ok, c, 1.0), np.nan)
        design = np.stack([np.ones(ok.sum()), u[ok], v[ok], u[ok] * v[ok], u[ok] ** 2, v[ok] ** 2], axis=1)
        err[ok] -= design @ np.linalg.lstsq(design, err[ok], rcond=None)[0]
        var = float(np.nanmean(err**2))
        if var <= 0.0:
            continue
        spread.append(var**0.5)
        h_corr, v_corr = [], []
        for lag in lags_native:
            a, b = err[:, lag:], err[:, :-lag]
            h_corr.append(float(np.nanmean(a * b) / var))
            a, b = err[lag:], err[:-lag]
            v_corr.append(float(np.nanmean(a * b) / var))
        per_h.append(h_corr)
        per_v.append(v_corr)
    if len(per_h) < 5:
        raise FitError(f"only {len(per_h)} of {len(picks)} frames have a floor/wall plane to measure the noise on; need 5")
    real_h, real_v = np.median(per_h, axis=0), np.median(per_v, axis=0)
    lag = np.array(lags_native, dtype=np.float64)
    grid = np.arange(0.1, 4.0001, 0.05)

    def model(s: float, scale: float) -> np.ndarray:
        return np.exp(-((lag * scale) ** 2) / (4.0 * s * s))

    loss = [float(((real_h - model(s, sx)) ** 2).sum() + ((real_v - model(s, sy)) ** 2).sum()) for s in grid]
    best = float(grid[int(np.argmin(loss))])
    return {"noise_corr_px": best, "lags_native": list(lags_native), "real_h": real_h.tolist(), "real_v": real_v.tolist(),
            "real": ((real_h + real_v) / 2).tolist(), "model": ((model(best, sx) + model(best, sy)) / 2).tolist(),
            "disparity_std_native_px": float(np.median(spread)), "frames_used": len(per_h)}


def depth_range(frames: np.ndarray) -> dict:
    """Percentiles of the depth that has a reading."""
    z = np.asarray(frames, dtype=np.float64).ravel()
    z = z[dm.is_valid(z)]
    if not len(z):
        raise FitError("no depth readings")
    lo, med, hi, top = np.percentile(z, [0.1, 50, 99.9, 99.0])
    return {"min": float(lo), "p50": float(med), "p99": float(top), "max": float(hi)}
