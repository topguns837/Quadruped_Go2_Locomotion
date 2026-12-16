# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pose maths for the depth camera. Pure Python: no torch or Isaac Sim imports."""

from __future__ import annotations

import math


def mount_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple[float, float, float, float]:
    """The camera's rotation in the robot's base frame as a ``(w, x, y, z)`` quaternion.

    REP-103: x forward, y left, z up; yaw, then pitch, then roll, each about the already rotated axes. Positive pitch
    tilts the camera down. The result is for Isaac Lab's ``world`` camera-offset convention (+X forward, +Z up), so no
    OpenGL or optical-frame correction is applied.
    """
    cr, sr = math.cos(math.radians(roll_deg) / 2), math.sin(math.radians(roll_deg) / 2)
    cp, sp = math.cos(math.radians(pitch_deg) / 2), math.sin(math.radians(pitch_deg) / 2)
    cy, sy = math.cos(math.radians(yaw_deg) / 2), math.sin(math.radians(yaw_deg) / 2)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )
