# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure the depth camera's mount from depth frames of a flat floor.

Stand the robot on a flat, level floor in its default pose, save some depth frames in metres as a .npy array
((H, W) or (N, H, W)) and measure the height of the robot's base frame above the floor. Then:

    python3 src/deploy/tools/calibrate_camera_mount.py frames.npy --base_height 0.337 --x 0.29 --y 0.0175

Height, pitch and roll are fitted from the floor. x and y cannot be seen from a floor and come from a tape measure.
Yaw cannot either and is reported as 0. The output is the ``mount:`` block for src/common/sensors/<sensor>.yaml.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "common"))
import depth_geometry as dg  # noqa: E402
import sensor_config as sc  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("frames", help=".npy file of z-depth in metres, (H, W) or (N, H, W)")
    parser.add_argument("--base_height", type=float, required=True, help="height of the base frame above the floor, m")
    parser.add_argument("--x", type=float, required=True, help="tape-measured: base frame to left imager, forward, m")
    parser.add_argument("--y", type=float, required=True, help="tape-measured: base frame to left imager, left, m")
    parser.add_argument("--sensor", default="d435_front", help="sensor file supplying the intrinsics")
    args = parser.parse_args()

    frames = np.load(args.frames)
    frames = frames[None] if frames.ndim == 2 else frames
    height, width = frames.shape[1:]
    k = np.array(sc.intrinsic_matrix(sc.load_sensor(args.sensor)["intrinsics"], width, height)).reshape(3, 3)
    fits, errors = [], []
    for frame in frames:
        try:
            fits.append(dg.fit_floor(frame, k))
        except dg.FloorFitError as e:
            errors.append(str(e))
    if not fits:
        print(f"error: no frame of {len(frames)} shows a usable floor ({errors[0]})", file=sys.stderr)
        return 1

    camera_height, pitch, roll = (float(np.median([getattr(f, a) for f in fits]))
                                  for a in ("height", "pitch_deg", "roll_deg"))
    print(f"# fitted from {len(fits)} of {len(frames)} frames; camera {camera_height:.3f} m above the floor")
    print("mount:")
    for key, value, digits in (("x", args.x, 4), ("y", args.y, 4), ("z", camera_height - args.base_height, 4),
                               ("roll_deg", roll, 2), ("pitch_deg", pitch, 2), ("yaw_deg", 0.0, 2)):
        print(f"  {key}: {round(value, digits) + 0.0}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
