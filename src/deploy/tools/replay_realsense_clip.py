# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a real RealSense recording into the camera window, as the robot would hand it to the policy.

RealSense Viewer shows the full-resolution stream out to about 12 m; the policy sees 106x60 pixels cut at 0.28-2.0 m. To
judge whether the simulated depth looks like the real one, look at the real one the same way: this resizes each frame to the
policy's image size (nearest pixel, never averaging a hole with a surface), cuts it to the sensor's range, and publishes it
through the same feed the simulator uses, so the same viewer draws it with the same size and colours:

    python3 src/deploy/tools/extract_realsense_bag.py ~/Documents/20261217_143351.db3 --out logs/perception_data/clip.npz
    python3 src/deploy/tools/replay_realsense_clip.py logs/perception_data/clip.npz --window 0:19
    /usr/bin/python3 src/common/camera_viewer.py --camera_feed_dir /tmp/camera_feed_real      # real, in one window
    /usr/bin/python3 src/common/camera_viewer.py                                              # the simulator, in another

The clip plays at the speed it was recorded at and loops until you stop it (``--once`` plays it once; ``--speed 0`` plays it
as fast as possible, for tests). Nothing is read from or written to the robot.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

COMMON = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "common")
sys.path.insert(0, COMMON)
import camera_feed as cf  # noqa: E402
import depth_math as dm  # noqa: E402
import sensor_config as sc  # noqa: E402

DEFAULT_FEED_DIR = "/tmp/camera_feed_real"


def prepare(frame_m: np.ndarray, height: int, width: int, near: float, far: float) -> np.ndarray:
    """What the robot hands the policy for one sensor frame: the nearest-pixel resize to the policy's image, then the range cut."""
    return dm.clip_range(dm.resize_nearest(frame_m, height, width), near, far)


def parse_window(spec: str) -> tuple[float, float]:
    parts = spec.split(":")
    try:
        start, stop = float(parts[0]), float(parts[1])
        if len(parts) != 2 or not 0 <= start < stop:
            raise ValueError
    except (ValueError, IndexError):
        raise SystemExit(f"error: --window {spec}: expected START:STOP in seconds, with 0 <= START < STOP") from None
    return start, stop


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip", help=".npz clip from extract_realsense_bag.py")
    parser.add_argument("--window", metavar="START:STOP", help="play only these seconds of the clip")
    parser.add_argument("--feed_dir", default=DEFAULT_FEED_DIR, help="folder to publish to (open the viewer on it)")
    parser.add_argument("--sensor", default="d435_front", help="sensor file: the image size and range the policy gets")
    parser.add_argument("--once", action="store_true", help="play the clip once and stop (default: loop)")
    parser.add_argument("--speed", type=float, default=1.0, help="1 = as recorded, 0 = as fast as possible")
    args = parser.parse_args()
    if args.speed < 0:
        parser.error("--speed must be >= 0")
    if not os.path.isfile(args.clip):
        raise SystemExit(f"error: {args.clip}: no such file")
    window = parse_window(args.window) if args.window else None

    sensor = sc.load_sensor(args.sensor)
    near, far = sensor["range"]["near"], sensor["range"]["far"]
    height, width = sensor["image"]["height"], sensor["image"]["width"]
    clip = np.load(args.clip)
    t = clip["t_s"].astype(np.float64) - float(clip["t_s"][0])
    keep = np.ones(len(t), dtype=bool) if window is None else (t >= window[0] - 1e-9) & (t <= window[1] + 1e-9)
    if not keep.any():
        raise SystemExit(f"error: --window {args.window}: no frames in that window (the clip is {t[-1]:.1f} s long)")
    index = np.flatnonzero(keep)
    depth = clip["depth_mm"]

    writer = cf.FeedWriter(args.feed_dir, num_envs=1, backend="real", near=near, far=far, hz=0.0)
    print(f"playing {os.path.basename(args.clip)}: {len(index)} frames, {t[index[-1]] - t[index[0]]:.1f} s, as the policy sees it "
          f"({width}x{height}, {near}-{far} m)")
    print(f"open the viewer on it with:  /usr/bin/python3 src/common/camera_viewer.py --camera_feed_dir {args.feed_dir}")
    sys.stdout.flush()
    try:
        while True:
            begin = time.time()
            for i in index:
                if args.speed > 0:
                    wait = (t[i] - t[index[0]]) / args.speed - (time.time() - begin)
                    if wait > 0:
                        time.sleep(wait)
                frame = prepare(depth[i].astype(np.float32) / 1000.0, height, width, near, far)
                writer.publish(lambda env, f=frame: (f, None), step=int(i), time_s=float(t[i]))
            if args.once:
                break
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
