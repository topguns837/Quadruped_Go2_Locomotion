# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Put robots on chosen terrain types of the Rough tile grid (shared by ``play.py --terrain`` and ``eval_terrain.py``).

The terrain is a grid of ``rows x columns`` tiles: a column is a terrain type (``steps_up``, ``gaps``, ``flat``, ...), a row is its
difficulty (0 easiest). Everything that decides *which* tiles is plain Python (testable without a simulator); only
:func:`place_robots` / :func:`place_envs` touch the Isaac scene, through ``u.scene.terrain``.
"""

from __future__ import annotations


def column_labels(mix) -> list[str]:
    """Terrain type of every grid column, e.g. `steps_up` or `flat`."""
    return [c.shape if c.variant in ("", None, "default") else f"{c.shape}_{c.variant}" for c in mix.columns]


def _label(column) -> str:
    return column.shape if column.variant in ("", None, "default") else f"{column.shape}_{column.variant}"


def resolve_terrain(name: str, columns) -> list[int]:
    """Grid columns that ``--terrain NAME`` means. ``columns`` is ``mix.columns`` (each has ``shape`` and ``variant``).

    ``NAME`` is an exact label (``steps_up``) or a bare shape, which stands for all of its variants (``steps`` -> ``steps_up`` and
    ``steps_down``). Raises ``ValueError`` listing the valid names when nothing matches.
    """
    wanted = name.strip()
    exact = [i for i, c in enumerate(columns) if _label(c) == wanted]
    if exact:
        return exact
    family = [i for i, c in enumerate(columns) if c.shape == wanted]
    if family:
        return family
    raise ValueError(f"unknown terrain {name!r}. Available: {', '.join(available_names(columns))}")


def available_names(columns) -> list[str]:
    """Every name ``--terrain`` accepts: each column's label, plus the bare shape of those that have variants."""
    names = {_label(c) for c in columns} | {c.shape for c in columns}
    return sorted(names)


def spread_assignment(cols: list[int], rows: list[int], n: int) -> tuple[list[int], list[int]]:
    """Terrain ``(levels, types)`` for ``n`` robots over the tiles ``rows x cols``.

    With at least as many robots as tiles the tiles repeat in turn; with fewer, tiles are picked evenly across the whole list so a
    handful of robots still shows the easy-to-hard range (4 robots over rows 0..9 -> rows 0, 3, 6, 9).
    """
    tiles = [(r, c) for c in cols for r in rows]
    if not tiles or n <= 0:
        raise ValueError("need at least one tile and one robot")
    if n >= len(tiles):
        chosen = [tiles[i % len(tiles)] for i in range(n)]
    else:
        step = (len(tiles) - 1) / max(n - 1, 1)
        chosen = [tiles[round(i * step)] for i in range(n)]
    return [r for r, _ in chosen], [c for _, c in chosen]


def place_envs(u, levels: list[int], types: list[int]) -> None:
    """Move robot i onto tile (row ``levels[i]``, column ``types[i]``). Call ``env.reset()`` afterwards so they actually move."""
    import torch

    terrain = u.scene.terrain
    terrain.terrain_levels[:] = torch.tensor(levels, device=u.device)
    terrain.terrain_types[:] = torch.tensor(types, device=u.device)
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]


def place_robots(u, cols: list[int], rows: list[int], reps: int) -> tuple[list[int], list[int]]:
    """Put robot i on tile (rows, cols) of the course at its centre and return its (row, col). ``num_envs`` = cols x rows x reps."""
    levels, types = [], []
    for c in cols:
        for r in rows:
            levels += [r] * reps
            types += [c] * reps
    place_envs(u, levels, types)
    return levels, types
