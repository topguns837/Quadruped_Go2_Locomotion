# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cached body-name lookups for Isaac Lab contact sensors.

`ContactSensor.body_names` asks the PhysX view for every prim path on each access (~30 ms at 2048 robots), and
`find_bodies` reads it again. The reward terms used to do both every control step, which made three foot terms cost
~190 ms of a ~250 ms step. The names never change after the sensor is built, so they are read once per sensor object.
No Isaac Lab import: works with any object that has `body_names` and `find_bodies`.
"""

from __future__ import annotations

_NAMES_ATTR = "_go2_cached_body_names"
_FIND_ATTR = "_go2_cached_find_bodies"


def body_names(sensor) -> list[str]:
    """The sensor's body names, read from the sensor once. Returns a copy."""
    cached = getattr(sensor, _NAMES_ATTR, None)
    if cached is None:
        cached = list(sensor.body_names)
        setattr(sensor, _NAMES_ATTR, cached)
    return list(cached)


def find_bodies(sensor, names: list[str]) -> tuple[list[int], list[str]]:
    """`sensor.find_bodies(names)`, evaluated once per distinct name list. Returns copies."""
    cache = getattr(sensor, _FIND_ATTR, None)
    if cache is None:
        cache = {}
        setattr(sensor, _FIND_ATTR, cache)
    key = tuple(names)
    if key not in cache:
        idx, resolved = sensor.find_bodies(list(names))
        cache[key] = (list(idx), list(resolved))
    idx, resolved = cache[key]
    return list(idx), list(resolved)
