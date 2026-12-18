# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Camera sensor files: ``src/common/sensors/<name>.yaml``.

One file describes one camera (mount, lens, image size, range, timing, noise). Training, play, sim2sim and deploy all
read it from here. Only the standard library and PyYAML are imported, so it loads before Isaac Sim and on the robot.
"""

from __future__ import annotations

import math
import os
from typing import Any

import yaml

SENSORS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sensors")

# section -> field -> kind. Every field is required and no other is accepted, so a typo cannot fall back silently.
_SCHEMA: dict[str, dict[str, str]] = {
    "mount": {k: "number" for k in ("x", "y", "z", "roll_deg", "pitch_deg", "yaw_deg")},
    "intrinsics": {"width": "size", "height": "size", "fx": "positive", "fy": "positive", "cx": "number", "cy": "number"},
    "image": {"width": "size", "height": "size"},
    "range": {"near": "positive", "far": "positive"},
    "timing": {"fps": "positive", "latency_ms": "interval"},
    "noise": {
        "disparity_px": "nonneg",
        "baseline_m": "positive",
        "subpixel_steps": "count",
        "dropout_1m": "fraction",
        "dropout_exp": "nonneg",
        "dropout_scale": "interval",
        "noise_corr_px": "nonneg",
        "dead_patch_prob": "fraction",
        "dead_patch_coverage": "unit_interval",
        "dead_patch_hold_s": "interval",
        "occlusion_margin_px": "nonneg",
        "shadow_max_width_px": "count",
    },
}


class SensorError(ValueError):
    """A sensor file is missing or malformed."""


def resolve_sensor_path(sensor: str) -> str:
    """A path ending in .yaml is used as-is; otherwise ``sensor`` is a name in ``src/common/sensors/``."""
    if sensor.endswith((".yaml", ".yml")):
        return sensor
    return os.path.join(SENSORS_DIR, f"{sensor}.yaml")


def load_sensor(sensor: str) -> dict[str, dict[str, Any]]:
    """Load and validate a sensor by name or path. Non-integer quantities are returned as floats."""
    path = resolve_sensor_path(sensor)
    if not os.path.isfile(path):
        available = sorted(os.path.splitext(f)[0] for f in os.listdir(SENSORS_DIR) if f.endswith(".yaml"))
        raise SensorError(f"sensor '{sensor}' not found at {path}; available: {', '.join(available)}")
    with open(path) as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise SensorError(f"{path}: a sensor file must be a mapping")
    _check_keys(path, "", raw, _SCHEMA)
    out: dict[str, dict[str, Any]] = {}
    for section, fields in _SCHEMA.items():
        if not isinstance(raw[section], dict):
            raise SensorError(f"{path}: {section} must be a mapping")
        _check_keys(path, f"{section}.", raw[section], fields)
        out[section] = {k: _value(path, f"{section}.{k}", kind, raw[section][k]) for k, kind in fields.items()}
    if out["range"]["near"] >= out["range"]["far"]:
        raise SensorError(f"{path}: range.near ({out['range']['near']}) must be below range.far ({out['range']['far']})")
    return out


def intrinsic_matrix(intrinsics: dict[str, Any], width: int, height: int) -> list[float]:
    """The row-major 3x3 camera matrix for a ``width`` x ``height`` image, scaled from ``intrinsics``."""
    sx, sy = width / intrinsics["width"], height / intrinsics["height"]
    if not math.isclose(sx, sy, rel_tol=0.01):
        raise SensorError(
            f"a {width}x{height} image has a different aspect ratio from the {intrinsics['width']}x"
            f"{intrinsics['height']} intrinsics; scaling would distort the lens (it needs a crop instead)"
        )
    return [intrinsics["fx"] * sx, 0.0, intrinsics["cx"] * sx, 0.0, intrinsics["fy"] * sy, intrinsics["cy"] * sy, 0.0, 0.0, 1.0]


def _check_keys(path: str, prefix: str, got: dict, expected: dict) -> None:
    unknown = sorted(f"{prefix}{k}" for k in set(got) - set(expected))
    if unknown:
        raise SensorError(f"{path}: unknown key(s) {unknown}; allowed {sorted(expected)}")
    missing = sorted(f"{prefix}{k}" for k in set(expected) - set(got))
    if missing:
        raise SensorError(f"{path}: missing key(s) {missing}")


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _value(path: str, key: str, kind: str, v: Any) -> Any:
    if kind == "size":
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise SensorError(f"{path}: {key} must be a positive integer (got {v!r})")
        return v
    if kind == "count":
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise SensorError(f"{path}: {key} must be a whole number >= 0 (got {v!r})")
        return v
    if kind == "unit_interval":
        if not (isinstance(v, list) and len(v) == 2 and all(map(_is_number, v)) and 0 <= v[0] <= v[1] <= 1):
            raise SensorError(f"{path}: {key} must be [min, max] with 0 <= min <= max <= 1 (got {v!r})")
        return [float(x) for x in v]
    if kind == "interval":
        if not (isinstance(v, list) and len(v) == 2 and all(map(_is_number, v)) and 0 <= v[0] <= v[1]):
            raise SensorError(f"{path}: {key} must be [min, max] with 0 <= min <= max (got {v!r})")
        return [float(x) for x in v]
    bounds = {"positive": "a positive number", "nonneg": "a number >= 0", "fraction": "a number from 0 to 1"}
    bad = (
        not _is_number(v)
        or (kind == "positive" and v <= 0)
        or (kind == "nonneg" and v < 0)
        or (kind == "fraction" and not 0 <= v <= 1)
    )
    if bad:
        raise SensorError(f"{path}: {key} must be {bounds.get(kind, 'a finite number')} (got {v!r})")
    return float(v)
