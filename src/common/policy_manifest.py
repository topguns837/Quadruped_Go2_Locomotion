# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""``policy_manifest.yaml``: written next to an exported ``policy.pt``, read by sim2sim and deploy before they run it.

A depth policy is tied to the camera it was trained with. The manifest records that camera, so editing the sensor file
later cannot silently change what the policy sees. Only the standard library and PyYAML are imported.
"""

from __future__ import annotations

import math
import os
import subprocess
from typing import Any

MANIFEST_NAME = "policy_manifest.yaml"
# What must match between training and the run. Noise and latency are training randomisation, and the backend is only
# how the simulator produced the image, so none of those is compared.
_COMPARED = {
    "mount": ("x", "y", "z", "roll_deg", "pitch_deg", "yaw_deg"),
    "intrinsics": ("width", "height", "fx", "fy", "cx", "cy"),
    "image": ("width", "height"),
    "range": ("near", "far"),
    "timing": ("fps",),
}


class ManifestError(RuntimeError):
    """The policy must not be run with this configuration."""


def git_commit() -> str | None:
    """Short hash of this checkout's HEAD, or None when git cannot tell (no repo, no git)."""
    try:
        out = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "--short", "HEAD"],
            capture_output=True, check=True, timeout=30, text=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return out.strip() or None


def manifest_path(policy_path: str) -> str:
    return os.path.join(os.path.dirname(policy_path), MANIFEST_NAME)


def write(policy_path: str, *, checkpoint: str, depth: dict | None, git_commit: str | None) -> str:
    """Write the manifest for ``policy_path``. ``depth`` is the run's ``env.depth`` settings, or None for a blind policy."""
    manifest: dict[str, Any] = {"kind": "depth" if depth else "blind", "checkpoint": checkpoint, "git_commit": git_commit}
    if depth:
        manifest["depth"] = depth
    import yaml

    path = manifest_path(policy_path)
    with open(path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)
    return path


def check(policy_path: str, sensor: str | None) -> None:
    """Refuse to run ``policy_path`` with ``sensor`` (a sensor name or path, None for no camera) if they do not fit.

    Raises:
        ManifestError: with every mismatch listed.
    """
    import yaml

    import sensor_config

    path = manifest_path(policy_path)
    if not os.path.isfile(path):
        if sensor is None:
            return  # exports from before manifests existed are all blind
        raise ManifestError(
            f"{policy_path} has no {MANIFEST_NAME}, so it cannot be shown to be a depth policy trained with '{sensor}'. "
            f"Re-export it with play.py, or remove the sensor to run it blind."
        )
    with open(path) as f:
        manifest = yaml.safe_load(f)
    kind = manifest.get("kind") if isinstance(manifest, dict) else None
    if kind not in ("blind", "depth"):
        raise ManifestError(f"{path}: 'kind' must be blind or depth (got {kind!r})")
    if kind == "blind":
        if sensor is not None:
            raise ManifestError(f"{policy_path} is a blind policy, but the configuration sets sensor '{sensor}'")
        return
    if sensor is None:
        raise ManifestError(f"{policy_path} is a depth policy and needs a camera, but the configuration sets no sensor")
    trained = manifest.get("depth")
    if not isinstance(trained, dict):
        raise ManifestError(f"{path}: a depth manifest needs its 'depth' settings")
    current = sensor_config.load_sensor(sensor)
    differences = [
        f"{section}.{key}: trained with {trained.get(section, {}).get(key)}, {sensor} has {current[section][key]}"
        for section, keys in _COMPARED.items()
        for key in keys
        if not _same(trained.get(section, {}).get(key), current[section][key])
    ]
    if differences:
        raise ManifestError(f"{policy_path} was trained with a different camera:\n  " + "\n  ".join(differences))


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return a == b
