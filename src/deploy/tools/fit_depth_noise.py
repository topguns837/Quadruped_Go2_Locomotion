# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fit the depth-noise model (src/common/depth_math.py) to clips from a real RealSense and print the ``noise:`` block.

Record with realsense-viewer, extract with src/deploy/tools/extract_realsense_bag.py, then:

    python3 src/deploy/tools/fit_depth_noise.py hall.npz floor.npz --static wall_1m.npz --static wall_2m.npz

- ``--static`` clips: the camera does not move (a tripod, facing a wall). Scatter of each pixel over time gives
  ``disparity_px`` most cleanly.
- other clips: any depth. A frame with a floor or wall in it gives ``disparity_px`` from the scatter about a fitted plane
  (weaker: it cannot tell noise from the surface not being flat); far depth gives ``subpixel_steps``.
- ``--floor`` clips: the camera looking at a floor (or a wall) the way the robot will, at its height and tilt. The dominant
  plane in each frame gives the holes: ``dropout_1m`` and ``dropout_exp`` (how much of the floor is missing at each
  distance, from the small holes only: the large dead areas a real image has are reported separately, not fitted),
  ``occlusion_margin_px`` (the strip at the left edge the right imager cannot see) and ``noise_corr_px`` (how blotchy the
  depth error is). A recording often mixes scenes, so a clip may be followed by a time window in seconds,
  ``--floor session.npz:0:19`` (and repeated for other windows). ``dropout_scale`` and the ``dead_patch_*`` settings are
  choices, never fitted.

Anything the clips cannot tell is reported as "not fitted" and keeps the value in the sensor file. Nothing is written:
paste the block (everything after the line of dashes) into src/common/sensors/<sensor>.yaml.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import yaml

COMMON = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "common")
sys.path.insert(0, COMMON)
import depth_fit as df  # noqa: E402
import sensor_config as sc  # noqa: E402


def load_clip(path: str) -> dict:
    if not os.path.isfile(path):
        raise SystemExit(f"error: {path}: no such file")
    z = np.load(path)
    return {
        "name": os.path.basename(path),
        "depth": z["depth_mm"].astype(np.float32) / 1000.0,
        "fx": float(z["fx"]), "fy": float(z["fy"]), "ppx": float(z["ppx"]), "ppy": float(z["ppy"]),
        "baseline_m": float(z["baseline_m"]),
        "t_s": z["t_s"].astype(np.float64) if "t_s" in z.files else np.arange(len(z["depth_mm"])) / 60.0,
    }


def parse_floor(spec: str) -> tuple[str, float | None, float | None]:
    """``path`` or ``path:start:stop`` (seconds from the start of the clip) -> (path, start, stop)."""
    parts = spec.split(":")
    if len(parts) == 1:
        return spec, None, None
    if len(parts) != 3:
        raise SystemExit(f"error: --floor {spec}: expected PATH or PATH:START:STOP (seconds)")
    try:
        start, stop = float(parts[1]), float(parts[2])
    except ValueError:
        raise SystemExit(f"error: --floor {spec}: START and STOP must be numbers (seconds)") from None
    if not 0 <= start < stop:
        raise SystemExit(f"error: --floor {spec}: need 0 <= START < STOP")
    return parts[0], start, stop


def floor_frames(specs: list[str], step: int) -> tuple[np.ndarray, dict]:
    """Every ``step``-th frame in each --floor window, joined; and the first clip's intrinsics."""
    chunks, first = [], None
    for spec in specs:
        path, start, stop = parse_floor(spec)
        clip = load_clip(path)
        keep = np.ones(len(clip["t_s"]), dtype=bool)
        t = clip["t_s"] - clip["t_s"][0]
        if start is not None:
            keep = (t >= start) & (t <= stop)
        if not keep.any():
            raise SystemExit(f"error: --floor {spec}: no frames in that window (the clip is {t[-1]:.1f} s long)")
        chunks.append(clip["depth"][keep][::step])
        first = first or clip
    return np.concatenate(chunks), first


def k_matrix(c: dict) -> np.ndarray:
    return np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1.0]])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips", nargs="*", help=".npz clips from extract_realsense_bag.py (any scene)")
    parser.add_argument("--static", action="append", default=[], help="clip of a static camera facing a surface (repeat)")
    parser.add_argument("--floor", action="append", default=[], metavar="CLIP[:START:STOP]",
                        help="clip of a floor/wall seen as the robot will see it, optionally a window in seconds (repeat)")
    parser.add_argument("--sensor", default="d435_front", help="sensor file: its values are kept where nothing is fitted")
    parser.add_argument("--frame_step", type=int, default=4, help="use every Nth frame of the moving clips")
    args = parser.parse_args()
    if not args.clips and not args.static and not args.floor:
        parser.error("give at least one clip")
    sensor = sc.load_sensor(args.sensor)
    noise, near, far = dict(sensor["noise"]), sensor["range"]["near"], sensor["range"]["far"]
    image = (sensor["image"]["height"], sensor["image"]["width"])
    clips = [load_clip(p) for p in args.clips]
    static_clips = [load_clip(p) for p in args.static]
    fitted: dict[str, str] = {}
    floor_depth, floor_clip = floor_frames(args.floor, args.frame_step) if args.floor else (None, None)
    first = (static_clips + clips + ([floor_clip] if floor_clip else []))[0]
    baseline, fx = first["baseline_m"], first["fx"]
    noise["baseline_m"] = round(baseline, 6)
    fitted["baseline_m"] = f"from the recording ({baseline * 1000:.2f} mm)"

    # disparity_px: static clips first (cleanest), else planes in the moving clips
    s_source = None
    if static_clips:
        tables = [df.sigma_vs_depth_from_frames(c["depth"]) for c in static_clips]
        s = df.fit_disparity_noise(df.merge_sigma_tables(tables), fx, baseline)
        s_source = f"scatter over time of {len(static_clips)} static clip(s)"
    else:
        tables = []
        for c in clips:
            for frame in c["depth"][:: args.frame_step]:
                try:
                    tables.append(df.sigma_vs_depth_from_plane(frame, k_matrix(c)))
                except df.FitError:
                    pass
        s = df.fit_disparity_noise(df.merge_sigma_tables(tables), fx, baseline) if tables else None
        if tables:
            s_source = f"scatter about a fitted floor/wall plane in {len(tables)} frames (floor flatness is mixed in)"
    if s is None:
        fitted["disparity_px"] = "not fitted: no static clip and no plane found in the other clips"
    else:
        noise["disparity_px"] = round(float(s), 4)
        fitted["disparity_px"] = s_source

    # subpixel_steps: any clip with far depth
    try:
        pieces = [c["depth"][:: args.frame_step] for c in clips + static_clips]
        if floor_depth is not None:
            pieces.append(floor_depth)
        far_frames = np.concatenate(pieces)
        noise["subpixel_steps"] = int(df.estimate_subpixel_steps(far_frames, fx, baseline))
        fitted["subpixel_steps"] = "disparity lattice of the far depth (0 = not quantized)"
    except df.FitError as e:
        fitted["subpixel_steps"] = f"not fitted: {e}"

    # holes: the speckle curve and left strip, and the blotchiness of the error, on a floor or wall plane at the policy image size
    hole_keys = ("dropout_1m", "dropout_exp", "noise_corr_px", "occlusion_margin_px")
    floor_report: list[str] = []
    if floor_depth is None:
        for key in hole_keys:
            fitted[key] = "not fitted: give --floor with a clip of the floor seen as the robot will see it"
    else:
        k = k_matrix(floor_clip)
        try:
            r = df.floor_hole_fit(floor_depth, k, near=near, far=far, image_size=image, baseline_m=baseline)
        except df.FitError as e:
            for key in ("dropout_1m", "dropout_exp", "occlusion_margin_px"):
                fitted[key] = f"not fitted: {e}"
        else:
            for key in ("dropout_1m", "dropout_exp"):
                noise[key] = round(float(r[key]), 4)
            noise["occlusion_margin_px"] = round(float(r["occlusion_margin_px"]), 3)
            how = f"{r['frames_used']} floor frames; {r['hole_fraction']:.2%} of the floor pixels in range are missing single holes"
            fitted["dropout_1m"] = f"{how}; power law over distance (table below)"
            fitted["dropout_exp"] = "slope of the dropout against distance, log-log"
            fitted["occlusion_margin_px"] = (
                f"{r['occlusion_margin_native_px']:.2f} px beyond fx*B/z at the sensor's {floor_depth.shape[-1]} px, "
                f"scaled to the policy image"
            )
            floor_report = ["  the floor: small holes real vs the fitted model, and the large dead areas (left strip excluded):"]
            for z, real, model, n, large in zip(*(r["bins"][k] for k in ("z", "real", "model", "n", "large")), strict=True):
                floor_report.append(
                    f"    z={z:.2f} m  small holes: real {real:6.2%} model {model:6.2%}  ({n} pixels)   large dead areas: {large:6.1%}"
                )
            floor_report.append(
                f"  large dead areas (not fitted, a choice in the sensor file: dead_patch_*): {r['patch_coverage_median']:.0%} of the surface "
                f"in view in the median frame (90th percentile {r['patch_coverage_p90']:.0%}); {r['patch_frame_share']:.0%} of the frames have any"
            )
            floor_report.append(
                f"  small holes that are one pixel at the policy image size: real {r['single_px_share']:.0%}, "
                f"model {r['model_single_px_share']:.0%}"
            )
        try:
            c = df.fit_noise_correlation(floor_depth, k, baseline_m=baseline, image_size=image)
        except df.FitError as e:
            fitted["noise_corr_px"] = f"not fitted: {e}"
        else:
            noise["noise_corr_px"] = round(float(c["noise_corr_px"]), 2)
            fitted["noise_corr_px"] = (
                f"{c['frames_used']} floor frames; autocorrelation of the depth error about the plane (table below)"
            )
            floor_report.append("  autocorrelation of the depth error, real vs the fitted Gaussian blur (lag in sensor pixels):")
            for lag, h, v, m in zip(c["lags_native"], c["real_h"], c["real_v"], c["model"], strict=True):
                floor_report.append(f"    lag {lag:2d}: along rows {h:5.2f}  down columns {v:5.2f}  model (mean of both) {m:5.2f}")
    fitted["dropout_scale"] = "not fitted: a chosen band, the spread of floors the policy should cope with; kept from the sensor file"
    fitted["dead_patch_prob"] = "not fitted: how many training episodes have large dead areas; kept from the sensor file"
    fitted["shadow_max_width_px"] = "not fitted: geometry, kept from the sensor file (fx*B/near at the policy image size, 10 px, plus margin)"

    names = [c["name"] for c in static_clips + clips] + [parse_floor(f)[0] for f in args.floor]
    print(f"fit of {', '.join(names)}, intrinsics fx={fx:.3f}")
    seen = [c["depth"][:: args.frame_step] for c in clips + static_clips] + ([floor_depth] if floor_depth is not None else [])
    rng = df.depth_range(np.concatenate(seen))
    print(f"depth seen: min {rng['min']:.2f} m, median {rng['p50']:.2f} m, max {rng['max']:.2f} m (range in the sensor file: "
          f"{near}-{far} m)")
    for key, why in fitted.items():
        print(f"  {key}: {why}")
    for line in floor_report:
        print(line)
    print("---")
    print(yaml.safe_dump({"noise": noise}, sort_keys=False).rstrip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
