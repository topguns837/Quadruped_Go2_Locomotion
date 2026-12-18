# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Turn a realsense-viewer recording into depth frames in metres and the stream's settings.

realsense-viewer's Record button writes a ROS 2 bag (``.db3``, an SQLite file) with the depth image PNG-compressed. This
reads it directly (standard library, numpy and OpenCV or Pillow; no ROS, no pyrealsense2) and never modifies it:

    python3 src/deploy/tools/extract_realsense_bag.py ~/Documents/20261217_140554.db3 --out logs/perception_data/clip.npz

The ``.npz`` holds ``depth_mm`` (N, H, W) uint16 with 0 = no reading, ``t_s`` (N,) seconds, and the intrinsics, baseline, fps
and device settings the fit needs (see src/deploy/tools/fit_depth_noise.py). Pixels are not filtered or hole-filled.
"""

from __future__ import annotations

import argparse
import math
import os
import sqlite3
import struct
import sys
from collections.abc import Iterator

import numpy as np

_DEPTH_TOPIC = "/device_0/sensor_0/Depth_0/image/data/compressedDepth"
_PREFIX = "/device_0/sensor_0"
_PNG = b"\x89PNG\r\n\x1a\n"


class BagError(RuntimeError):
    """The file is not a readable realsense-viewer depth recording."""


# -- ROS 2 CDR, just the two message types in these bags -----------------------------------------------------------------
def _align(pos: int, n: int = 4) -> int:
    return pos + (-pos % n)


def cdr_string(blob: bytes) -> str:
    """The text of a std_msgs/String message."""
    (length,) = struct.unpack_from("<I", blob, 4)
    return blob[8 : 8 + max(length - 1, 0)].decode("utf-8", errors="replace")


def cdr_compressed_image(blob: bytes) -> tuple[str, bytes]:
    """(format, data) of a sensor_msgs/CompressedImage message."""
    pos = 4 + 8  # encapsulation header, then the stamp (int32 sec, uint32 nanosec)

    def read_bytes(pos: int) -> tuple[bytes, int]:
        pos = _align(pos)
        (length,) = struct.unpack_from("<I", blob, pos)
        return blob[pos + 4 : pos + 4 + length], pos + 4 + length

    _frame_id, pos = read_bytes(pos)
    fmt, pos = read_bytes(pos)
    data, _ = read_bytes(pos)
    return fmt.rstrip(b"\x00").decode(errors="replace"), data


def _decode_png(data: bytes) -> np.ndarray:
    start = data.find(_PNG)  # ROS' compressedDepth puts a 12-byte config header in front of the PNG
    if start < 0:
        raise BagError("a depth message does not contain a PNG")
    png = data[start:]
    try:
        import cv2

        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    except ImportError:
        import io

        from PIL import Image

        image = np.asarray(Image.open(io.BytesIO(png)))
    if image is None or image.ndim != 2:
        raise BagError("a depth PNG did not decode to a single-channel image")
    return image


def _keyvalues(text: str) -> dict[str, str]:
    out = {}
    for part in text.split(";"):
        if "=" in part:
            key, value = part.split("=", 1)
            out[key.strip()] = value.strip()
    return out


# -- reading -------------------------------------------------------------------------------------------------------------
def _open(path: str) -> sqlite3.Connection:
    if not os.path.isfile(path):
        raise BagError(f"{path}: no such file")
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        conn.execute("select count(*) from topics").fetchone()
    except sqlite3.DatabaseError as e:
        raise BagError(f"{path}: not a ROS 2 bag (.db3): {e}") from e
    return conn


def _topic_id(conn: sqlite3.Connection, name: str) -> int | None:
    row = conn.execute("select id from topics where name=?", (name,)).fetchone()
    return None if row is None else row[0]


def _first_string(conn: sqlite3.Connection, topic: str) -> str | None:
    tid = _topic_id(conn, topic)
    row = None if tid is None else conn.execute(
        "select data from messages where topic_id=? order by timestamp limit 1", (tid,)).fetchone()
    return None if row is None else cdr_string(row[0])


def _option(conn: sqlite3.Connection, name: str) -> float | None:
    text = _first_string(conn, f"{_PREFIX}/option/{name}/value")
    try:
        return None if text is None else float(text)
    except ValueError:
        return None


def read_info(path: str) -> dict:
    """The stream's resolution, intrinsics, rates and the device settings that shape the noise."""
    conn = _open(path)
    try:
        tid = _topic_id(conn, _DEPTH_TOPIC)
        n, t0, t1 = conn.execute(
            "select count(*), min(timestamp), max(timestamp) from messages where topic_id=?", (tid,)
        ).fetchone() if tid is not None else (0, None, None)
        if not n:
            raise BagError(f"{path}: no depth frames ({_DEPTH_TOPIC}); record the Depth stream in realsense-viewer")
        cam = _keyvalues(_first_string(conn, f"{_PREFIX}/Depth_0/camera_info") or "")
        stream = _keyvalues(_first_string(conn, f"{_PREFIX}/Depth_0/info") or "")
        device = _keyvalues(_first_string(conn, "/device_0/info") or "")
        try:
            width, height = int(cam["width"]), int(cam["height"])
            fx, fy, ppx, ppy = (float(cam[k]) for k in ("fx", "fy", "ppx", "ppy"))
        except (KeyError, ValueError) as e:
            raise BagError(f"{path}: the depth camera_info is missing or malformed ({e})") from e
        baseline_mm = _option(conn, "Stereo_Baseline")
        units = _option(conn, "Depth_Units")
        emitter = _option(conn, "Emitter_Enabled")
        return {
            "width": width, "height": height, "fx": fx, "fy": fy, "ppx": ppx, "ppy": ppy,
            "hfov_deg": math.degrees(2 * math.atan(width / 2 / fx)),
            "vfov_deg": math.degrees(2 * math.atan(height / 2 / fy)),
            "frames": int(n),
            "duration_s": (t1 - t0) / 1e9,
            "measured_fps": (n - 1) / ((t1 - t0) / 1e9) if n > 1 and t1 > t0 else float("nan"),
            "configured_fps": int(stream["fps"]) if "fps" in stream else None,
            "depth_units": 0.001 if units is None else units,
            "baseline_m": None if baseline_mm is None else baseline_mm / 1000.0,
            "laser_power": _option(conn, "Laser_Power"),
            "emitter_enabled": None if emitter is None else bool(emitter),
            "visual_preset": _option(conn, "Visual_Preset"),
            "device": device.get("Name", ""),
            "firmware": device.get("Firmware Version", ""),
            "usb_type": device.get("Usb Type Descriptor", ""),
        }
    finally:
        conn.close()


def iter_depth_frames(
    path: str, start: int = 0, stop: int | None = None, stride: int = 1
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield ``(time_s, depth)`` per depth frame, depth as float32 metres with 0.0 where the sensor gave no reading.

    ``start``/``stop``/``stride`` pick frames by index (0-based, in time order), so a long recording can be sampled.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    units = read_info(path)["depth_units"]
    conn = _open(path)
    try:
        tid = _topic_id(conn, _DEPTH_TOPIC)
        rows = conn.execute("select timestamp, data from messages where topic_id=? order by timestamp", (tid,))
        for index, (t_ns, blob) in enumerate(rows):
            if stop is not None and index >= stop:
                break
            if index < start or (index - start) % stride:
                continue
            _fmt, data = cdr_compressed_image(blob)
            yield t_ns / 1e9, _decode_png(data).astype(np.float32) * np.float32(units)
    finally:
        conn.close()


def extract(path: str, out: str, start: int = 0, stop: int | None = None, stride: int = 1) -> dict:
    """Write the ``.npz`` for ``path`` and return its info dict."""
    info = read_info(path)
    times, frames = [], []
    for t, z in iter_depth_frames(path, start, stop, stride):
        times.append(t)
        frames.append(np.clip(np.rint(z * 1000.0), 0, 65535).astype(np.uint16))
    if not frames:
        raise BagError("no frames in the selected range")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    numeric = {k: np.asarray(v, dtype=float) for k, v in info.items() if isinstance(v, (int, float)) and v is not None}
    np.savez_compressed(out, depth_mm=np.stack(frames), t_s=np.asarray(times) - times[0], **numeric,
                        device=info["device"], source=os.path.basename(path))
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bag", help="realsense-viewer recording (.db3)")
    parser.add_argument("--out", default=None, help="output .npz (default logs/perception_data/<bag name>.npz)")
    parser.add_argument("--start", type=int, default=0, help="first frame index")
    parser.add_argument("--stop", type=int, default=None, help="stop before this frame index")
    parser.add_argument("--stride", type=int, default=1, help="keep every Nth frame")
    parser.add_argument("--info_only", action="store_true", help="print the stream settings and exit")
    args = parser.parse_args()
    try:
        info = read_info(args.bag)
        for key, value in info.items():
            print(f"{key}: {value:.6g}" if isinstance(value, float) else f"{key}: {value}")
        if args.info_only:
            return 0
        out = args.out or os.path.join("logs", "perception_data", os.path.splitext(os.path.basename(args.bag))[0] + ".npz")
        extract(args.bag, out, args.start, args.stop, args.stride)
    except BagError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
