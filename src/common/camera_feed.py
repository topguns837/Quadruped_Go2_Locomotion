# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The camera feed shared between a running simulator and the viewer window (src/common/camera_viewer.py).

The simulator and the viewer are separate processes (Isaac Sim's Python has no GUI toolkit). They agree on a folder of
three files, each replaced atomically so a reader never sees a half-written one:

    frame.bin    written by the sim: a 4-byte header length, a JSON header (``env``, ``step``, ``time_s``,
                 ``written_at``, ``height``, ``width``, ``has_rgb``), then the depth as float32 metres (H*W values)
                 and, if present, the RGB as uint8 (H*W*3 values)
    meta.json    written by the sim: ``num_envs``, ``backend``, ``has_rgb``, ``near``, ``far``, ``hz``
    select.json  written by the viewer: ``{"env": N}``, the robot the user picked

Only the selected env's image is written, so the cost does not grow with the number of envs. The reading side (viewer) uses
only the standard library, because the container's system Python has tkinter but no numpy; the writing side (the sim)
imports numpy when it publishes, and :func:`frame_arrays` does when you ask for arrays.
"""

from __future__ import annotations

import json
import math
import os
import struct
import time
from array import array
from collections.abc import Callable, Iterable

DEFAULT_DIR = "/tmp/camera_feed"
FRAME_FILE = "frame.bin"
META_FILE = "meta.json"
SELECT_FILE = "select.json"


def _atomic_write(path: str, write: Callable) -> None:
    """Write through ``write(file_object)`` to a temp file next to ``path``, then rename it over ``path``."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def _read_json(path: str) -> dict | None:
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_meta(directory: str) -> dict | None:
    """The sim's description of the feed, or None before the sim has written it."""
    return _read_json(os.path.join(directory, META_FILE))


def read_frame(directory: str) -> dict | None:
    """The latest frame, or None. ``depth`` is an ``array('f')`` of H*W metres, ``rgb`` is H*W*3 bytes or None, and
    ``shape`` is (H, W); also ``env``, ``step``, ``time_s``, ``written_at``. Standard library only."""
    try:
        with open(os.path.join(directory, FRAME_FILE), "rb") as f:
            blob = f.read()
        (header_len,) = struct.unpack_from("<I", blob, 0)
        header = json.loads(blob[4 : 4 + header_len])
        h, w = int(header["height"]), int(header["width"])
        start = 4 + header_len
        depth = array("f")
        depth.frombytes(blob[start : start + 4 * h * w])
        start += 4 * h * w
        rgb = blob[start : start + 3 * h * w] if header["has_rgb"] else None
        if len(depth) != h * w or (rgb is not None and len(rgb) != 3 * h * w):
            return None
        return {
            "depth": depth,
            "rgb": rgb,
            "shape": (h, w),
            "env": int(header["env"]),
            "step": int(header["step"]),
            "time_s": float(header["time_s"]),
            "written_at": float(header["written_at"]),
        }
    except (OSError, ValueError, KeyError, struct.error):
        return None


def frame_arrays(frame: dict):
    """(depth (H, W) float32, rgb (H, W, 3) uint8 or None) as numpy arrays, for code that has numpy."""
    import numpy as np

    h, w = frame["shape"]
    depth = np.frombuffer(frame["depth"], dtype=np.float32).reshape(h, w)
    rgb = None if frame["rgb"] is None else np.frombuffer(frame["rgb"], dtype=np.uint8).reshape(h, w, 3)
    return depth, rgb


def write_selection(directory: str, env: int) -> None:
    """Tell the sim which robot to publish (called by the viewer's dropdown)."""
    os.makedirs(directory, exist_ok=True)
    _atomic_write(os.path.join(directory, SELECT_FILE), lambda f: f.write(json.dumps({"env": int(env)}).encode()))


class FeedWriter:
    """The simulator side: publishes the selected env's depth (and RGB) at ``hz`` and honours the viewer's selection."""

    def __init__(
        self,
        directory: str,
        num_envs: int,
        backend: str,
        near: float,
        far: float,
        hz: float = 10.0,
        initial_env: int = 0,
    ):
        if not 0 <= initial_env < num_envs:
            raise ValueError(f"camera_env {initial_env} is outside 0..{num_envs - 1}")
        self.directory = directory
        self.num_envs = num_envs
        self.backend = backend
        self.near = near
        self.far = far
        self.hz = hz
        self._env = initial_env
        self._last_time: float | None = None
        self._has_rgb = False
        os.makedirs(directory, exist_ok=True)
        self._write_meta()

    def _write_meta(self) -> None:
        meta = {
            "num_envs": self.num_envs,
            "backend": self.backend,
            "has_rgb": self._has_rgb,
            "near": self.near,
            "far": self.far,
            "hz": self.hz,
        }
        _atomic_write(os.path.join(self.directory, META_FILE), lambda f: f.write(json.dumps(meta).encode()))

    def selected_env(self) -> int:
        """The env the viewer picked, clamped to the real range; the previous choice if the file is missing or corrupt."""
        data = _read_json(os.path.join(self.directory, SELECT_FILE))
        if data is not None:
            try:
                self._env = min(max(int(data["env"]), 0), self.num_envs - 1)
            except (KeyError, TypeError, ValueError):
                pass
        return self._env

    def publish(self, fetch: Callable, step: int, time_s: float) -> bool:
        """Write a frame unless one was written less than 1/hz of sim time ago. ``fetch(env)`` returns (depth, rgb|None).

        ``fetch`` is only called when a frame is written, so the sensor read costs nothing between publishes.
        """
        if self.hz > 0 and self._last_time is not None and time_s - self._last_time < 1.0 / self.hz - 1e-9:
            return False
        import numpy as np  # the sim has numpy; the viewer, which only reads, does not

        env = self.selected_env()
        depth, rgb = fetch(env)
        self._last_time = time_s
        depth = np.ascontiguousarray(depth, dtype="<f4")
        h, w = depth.shape
        header = json.dumps(
            {
                "env": env,
                "step": int(step),
                "time_s": float(time_s),
                "written_at": time.time(),
                "height": h,
                "width": w,
                "has_rgb": rgb is not None,
            }
        ).encode()
        payload = struct.pack("<I", len(header)) + header + depth.tobytes()
        if rgb is not None:
            payload += np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
        _atomic_write(os.path.join(self.directory, FRAME_FILE), lambda f: f.write(payload))
        if (rgb is not None) != self._has_rgb:
            self._has_rgb = rgb is not None
            self._write_meta()
        return True


# RealSense Viewer's "Jet" colour map (librealsense src/proc/colorizer.cpp), as (r, g, b) control points spread evenly
# over the range: near is blue, far is dark red. The same colour then means the same distance in both windows.
_JET = ((0, 0, 255), (0, 255, 255), (255, 255, 0), (255, 0, 0), (50, 0, 0))


def _jet_table(size: int = 1024) -> tuple[bytes, ...]:
    """The colour map sampled into ``size`` entries (3 bytes each); built once."""
    last = len(_JET) - 1
    table = []
    for i in range(size):
        x = i / (size - 1) * last
        k = min(int(x), last - 1)
        f = x - k
        a, b = _JET[k], _JET[k + 1]
        table.append(bytes(int(round(a[c] + (b[c] - a[c]) * f)) for c in range(3)))
    return tuple(table)


_JET_TABLE = _jet_table()


def colorize_depth(depth: Iterable[float], near: float, far: float) -> bytes:
    """Depth values (metres, flat, row by row) -> RGB bytes, 3 per pixel, in RealSense Viewer's Jet over ``[near, far]``.

    The range is fixed (not rescaled per frame), so a colour is a distance. Black means no reading: zero, negative,
    NaN, infinite, or outside ``[near, far]`` (the sensor's usable range).
    Plain Python on purpose (see the module docstring); 106x60 pixels take a few milliseconds.
    """
    if not far > near:
        raise ValueError(f"far ({far}) must be greater than near ({near})")
    span = far - near
    top = len(_JET_TABLE) - 1
    out = bytearray()
    for d in depth:
        if not (math.isfinite(d) and d > 0 and near <= d <= far):
            out += b"\x00\x00\x00"
            continue
        out += _JET_TABLE[int((d - near) / span * top + 0.5)]
    return bytes(out)


def grayscale_depth(depth: Iterable[float], near: float, far: float) -> bytes:
    """Depth values (metres, flat, row by row) -> RGB bytes of a gray ramp: ``near`` is white, ``far`` is black.

    The same fixed range and the same rule as :func:`colorize_depth` (black = no reading: zero, negative, NaN, infinite or
    outside ``[near, far]``), so a missing reading and the far limit look alike; use the Jet view to tell them apart.
    This is the plainest view of what the network is given: one number per pixel, nothing added.
    """
    if not far > near:
        raise ValueError(f"far ({far}) must be greater than near ({near})")
    span = far - near
    out = bytearray()
    for d in depth:
        if not (math.isfinite(d) and d > 0 and near <= d <= far):
            out += b"\x00\x00\x00"
            continue
        level = int((far - d) / span * 255 + 0.5)
        out += bytes((level, level, level))
    return bytes(out)
