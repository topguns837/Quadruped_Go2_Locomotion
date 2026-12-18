# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab side of the terrain: ``terrain.yaml`` -> a ``TerrainGeneratorCfg`` whose columns are our height fields.

The shapes themselves (``height_fields.py``) and the file loader (``terrain_config.py``) need no Isaac Sim. This module only
wraps them for Isaac Lab's height-field mesher.
"""

from __future__ import annotations

import numpy as np
import trimesh
from dataclasses import MISSING

from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg
from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh
from isaaclab.utils import configclass

from . import terrain_config as tc

VERTICAL_SCALE = 0.005
"""Height resolution of the mesh (m). Every shape height is rounded to a multiple of this."""
SLOPE_THRESHOLD = 0.75
"""Isaac Lab makes surfaces steeper than this vertical, so steps and gap walls are not ramps (our smooth slopes stay at 0.30)."""
BORDER_WIDTH = 70.0
"""Flat apron around the whole grid (m); a robot cannot walk off it within an episode (same as the flat task)."""


def column_terrain(difficulty: float, cfg: ColumnTerrainCfg):
    """Mesh and spawn origin of one grid column at ``difficulty``.

    Isaac Lab's ``@height_field_to_mesh`` wrapper, copied, with one change: the spawn height is the highest point of the
    ``pad_m`` square instead of the central 2 m square, so a smaller pad can have features right next to it without the robot
    being dropped from above them.
    """
    if 0 < cfg.border_width < cfg.horizontal_scale:
        raise ValueError(f"The border width ({cfg.border_width}) must be at least the horizontal scale ({cfg.horizontal_scale}).")
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale) + 1
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale) + 1
    border_pixels = int(cfg.border_width / cfg.horizontal_scale) + 1
    heights = np.zeros((width_pixels, length_pixels), dtype=np.int16)
    inner = [(dim - 2 * border_pixels) * cfg.horizontal_scale for dim in (width_pixels, length_pixels)]

    seed = None if cfg.seed is None else [int(cfg.seed), int(round(difficulty * 1e6))]
    rng = np.random.default_rng(seed if seed is not None else np.random.randint(0, 2**31 - 1))
    column = tc.Column(cfg.shape, "", dict(cfg.shape_kwargs), tuple(cfg.difficulty_slice))
    z = tc.make_tile(column, difficulty, inner[0], cfg.horizontal_scale, rng, pad_m=cfg.pad_m)
    heights[border_pixels:-border_pixels, border_pixels:-border_pixels] = tc.to_vertical_units(z, cfg.vertical_scale)

    vertices, triangles = convert_height_field_to_mesh(heights, cfg.horizontal_scale, cfg.vertical_scale, cfg.slope_threshold)
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles)
    half = cfg.pad_m / 2
    x1, x2 = int((cfg.size[0] * 0.5 - half) / cfg.horizontal_scale), int((cfg.size[0] * 0.5 + half) / cfg.horizontal_scale)
    y1, y2 = int((cfg.size[1] * 0.5 - half) / cfg.horizontal_scale), int((cfg.size[1] * 0.5 + half) / cfg.horizontal_scale)
    origin = np.array([0.5 * cfg.size[0], 0.5 * cfg.size[1], np.max(heights[x1:x2, y1:y2]) * cfg.vertical_scale])
    return [mesh], origin


@configclass
class ColumnTerrainCfg(HfTerrainBaseCfg):
    """One terrain type (and variant) of the grid: a shape from ``height_fields.py`` with its arguments."""

    function = column_terrain

    shape: str = MISSING
    """Name in ``height_fields.TERRAINS``."""
    shape_kwargs: dict = {}
    """Extra arguments of the shape (the type's ``params`` and its variant)."""
    difficulty_slice: tuple = (0.0, 1.0)
    """Part of the 0-1 difficulty scale this type uses."""
    pad_m: float = 2.0
    """Side of the flat spawn square (m), the same for every column (``tile.pad_m``)."""


def make_generator_cfg(mix: tc.TerrainMix, seed: int | None = None) -> TerrainGeneratorCfg:
    """The terrain grid for ``mix``: ``rows`` difficulty rows by one column per ``mix.columns`` entry, ordered, not random."""
    total = len(mix.columns)
    sub_terrains = {}
    for column in mix.columns:
        name = f"{column.shape}_{column.variant}" if column.variant else column.shape
        if name in sub_terrains:
            sub_terrains[name].proportion += 1.0 / total
            continue
        sub_terrains[name] = ColumnTerrainCfg(
            proportion=1.0 / total,
            size=(mix.size_m, mix.size_m),
            horizontal_scale=mix.resolution_m,
            vertical_scale=VERTICAL_SCALE,
            slope_threshold=SLOPE_THRESHOLD,
            shape=column.shape,
            shape_kwargs=dict(column.kwargs),
            difficulty_slice=tuple(column.difficulty),
            pad_m=mix.pad_m,
        )
    return TerrainGeneratorCfg(
        seed=seed,
        curriculum=True,  # an ordered grid (column = type, row = difficulty); the robots' levels are handled by the curriculum term
        size=(mix.size_m, mix.size_m),
        border_width=BORDER_WIDTH,
        num_rows=mix.rows,
        num_cols=total,
        horizontal_scale=mix.resolution_m,
        vertical_scale=VERTICAL_SCALE,
        slope_threshold=SLOPE_THRESHOLD,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        sub_terrains=sub_terrains,
    )
