# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Loads ``terrain.yaml``: which terrain types a run trains on, how many tiles each gets, and each type's limits.

Pure python + numpy (no Isaac Sim), so it is checked on the host. :func:`load` validates the file and turns it into a
:class:`TerrainMix` of one :class:`Column` per grid column; :func:`make_tile` builds the height field of one column at a
row's difficulty; :func:`summary` is what the run's log prints; :func:`dump` writes the file back out for the run folder.
"""

from __future__ import annotations

import copy
import importlib.util
import inspect
import math
import os
from dataclasses import dataclass, field

import numpy as np
import yaml

try:
    from . import height_fields as hf
except ImportError:  # loaded by file path: host tests and tools, where the package's Isaac imports are not available
    _spec = importlib.util.spec_from_file_location(
        "height_fields", os.path.join(os.path.dirname(os.path.abspath(__file__)), "height_fields.py")
    )
    hf = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(hf)

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "terrain.yaml")
_TOP = {"tile", "curriculum", "types"}
_TILE = {"size_m", "resolution_m", "rows", "columns", "pad_m"}
_CURRICULUM = {"flat_share_floor", "enabled", "start_row"}
_TYPE = {"enabled", "weight", "difficulty", "params", "variants"}
_FIXED_ARGS = {"difficulty", "size_m", "horizontal_scale", "rng", "pad_m"}  # pad_m is one number for the whole tile


@dataclass(frozen=True)
class Column:
    """One grid column: a shape, the part of the difficulty scale it uses and its extra arguments."""

    shape: str
    variant: str
    kwargs: dict = field(default_factory=dict, compare=False)
    difficulty: tuple = (0.0, 1.0)

    def difficulty_at(self, level: float) -> float:
        lo, hi = self.difficulty
        return lo + (hi - lo) * level


@dataclass
class TerrainMix:
    size_m: float
    resolution_m: float
    rows: int
    columns: tuple
    raw: dict
    flat_share_floor: float = 0.0
    pad_m: float = hf.PAD_M
    level_curriculum: bool = True
    start_row: int = 3


def _shape_args(shape: str) -> set:
    return set(inspect.signature(hf.TERRAINS[shape]).parameters) - _FIXED_ARGS


def _check_keys(where: str, given, allowed) -> None:
    extra = sorted(set(given) - set(allowed))
    if extra:
        raise ValueError(f"terrain config: unknown key(s) {extra} in {where}; allowed: {sorted(allowed)}")


def _check_kwargs(where: str, shape: str, kwargs: dict) -> None:
    allowed = _shape_args(shape)
    bad = sorted(set(kwargs) - allowed)
    if bad:
        raise ValueError(f"terrain config: {where} has unknown argument(s) {bad} for shape '{shape}'; allowed: {sorted(allowed)}")


def _largest_remainder(weights: list, total: int) -> list:
    exact = [w / sum(weights) * total for w in weights]
    counts = [int(math.floor(e + 1e-9)) for e in exact]
    order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - counts[i]), i))
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


def load(source) -> TerrainMix:
    """Read and validate a terrain file (path) or an already parsed dict. Raises ``ValueError`` saying what is wrong."""
    if isinstance(source, (str, os.PathLike)):
        with open(source) as f:
            raw = yaml.safe_load(f)
    else:
        raw = source
    raw = copy.deepcopy(raw)
    if not isinstance(raw, dict):
        raise ValueError("terrain config: the file must be a mapping with tile, curriculum and types")
    _check_keys("the top level", raw, _TOP)
    tile, curriculum, types = raw.get("tile", {}), raw.get("curriculum", {}), raw.get("types", {})
    _check_keys("tile", tile, _TILE)
    _check_keys("curriculum", curriculum, _CURRICULUM)
    size_m, resolution_m = float(tile.get("size_m", 8.0)), float(tile.get("resolution_m", 0.05))
    rows, n_columns = int(tile.get("rows", 10)), int(tile.get("columns", 20))
    if min(size_m, resolution_m) <= 0 or min(rows, n_columns) < 1:
        raise ValueError("terrain config: tile size, resolution, rows and columns must be positive")

    pad_m = tile.get("pad_m", hf.PAD_M)
    if isinstance(pad_m, bool) or not isinstance(pad_m, (int, float)) or not 1.0 <= pad_m <= size_m / 2 - 0.5:
        raise ValueError(
            f"terrain config: tile.pad_m must be a number from 1.0 (room for the robot) to {size_m / 2 - 0.5:g} (half the tile minus 0.5), got {pad_m!r}"
        )

    enabled = []
    for name, spec in types.items():
        if name not in hf.TERRAINS:
            raise ValueError(f"terrain config: unknown terrain type '{name}'; known: {sorted(hf.TERRAINS)}")
        spec = spec or {}
        _check_keys(f"type '{name}'", spec, _TYPE)
        if "weight" not in spec:
            raise ValueError(f"terrain config: type '{name}' needs a weight")
        weight = float(spec["weight"])
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"terrain config: weight of '{name}' must be zero or more, got {spec['weight']}")
        lo_hi = spec.get("difficulty", [0.0, 1.0])
        if not (isinstance(lo_hi, (list, tuple)) and len(lo_hi) == 2 and 0.0 <= lo_hi[0] <= lo_hi[1] <= 1.0):
            raise ValueError(f"terrain config: difficulty of '{name}' must be [lo, hi] with 0 <= lo <= hi <= 1, got {lo_hi}")
        params = dict(spec.get("params") or {})
        _check_kwargs(f"params of '{name}'", name, params)
        variants = dict(spec.get("variants") or {"": {}})
        for vname, vkw in variants.items():
            _check_kwargs(f"variant '{vname}' of '{name}'", name, dict(vkw or {}))
        if spec.get("enabled", True):
            enabled.append((name, weight, tuple(float(v) for v in lo_hi), params, variants))
    if not enabled:
        raise ValueError("terrain config: no terrain type is enabled")
    if sum(w for _, w, *_ in enabled) <= 0:
        raise ValueError("terrain config: the weights of the enabled types add up to 0")

    counts = _largest_remainder([w for _, w, *_ in enabled], n_columns)
    columns = []
    for (name, _, lo_hi, params, variants), count in zip(enabled, counts):
        if count and count < len(variants):
            raise ValueError(f"terrain config: '{name}' has {len(variants)} variants but only {count} column(s) to share")
        share = [count // len(variants) + (1 if i < count % len(variants) else 0) for i in range(len(variants))]
        for (vname, vkw), n in zip(variants.items(), share):
            kwargs = {**params, **dict(vkw or {})}
            columns += [Column(name, vname, copy.deepcopy(kwargs), lo_hi)] * n
    flat_share = sum(c.shape == "flat" for c in columns) / n_columns
    floor = float(curriculum.get("flat_share_floor", 0.0))
    if flat_share + 1e-9 < floor:
        raise ValueError(f"terrain config: flat tiles are {flat_share:.0%} of the grid, below flat_share_floor {floor:.0%}")
    enabled = curriculum.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("terrain config: curriculum.enabled must be true or false")
    start_row = curriculum.get("start_row", 3)
    if isinstance(start_row, bool) or not isinstance(start_row, int) or not 0 <= start_row < rows:
        raise ValueError(f"terrain config: curriculum.start_row must be a whole number from 0 to {rows - 1}, got {start_row!r}")
    return TerrainMix(size_m, resolution_m, rows, tuple(columns), raw, floor, float(pad_m), enabled, start_row)


def make_tile(column: Column, level: float, size_m: float, resolution_m: float, rng, pad_m: float = hf.PAD_M) -> np.ndarray:
    """Height field (m) of ``column``'s terrain at row difficulty ``level`` (0-1, before the column's difficulty slice)."""
    return hf.TERRAINS[column.shape](column.difficulty_at(level), size_m, resolution_m, rng, pad_m=pad_m, **column.kwargs)


def to_vertical_units(z: np.ndarray, vertical_scale: float) -> np.ndarray:
    """Heights in metres to whole ``vertical_scale`` steps as ``int16``, which is what Isaac Lab's height-field mesher takes."""
    return np.round(np.asarray(z) / vertical_scale).astype(np.int16)


def summary(mix: TerrainMix) -> str:
    """A table of the grid for the run's log: columns and share of the tiles per type (and variant)."""
    total = len(mix.columns)
    lines = [
        f"Terrain mix: {total} columns x {mix.rows} rows, {mix.size_m:g} m tiles at {mix.resolution_m:g} m, {mix.pad_m:g} m pad",
    ]
    per_type = {}
    for c in mix.columns:
        by_variant = per_type.setdefault(c.shape, {})
        by_variant[c.variant] = by_variant.get(c.variant, 0) + 1
    for shape, by_variant in per_type.items():
        n = sum(by_variant.values())
        split = ", ".join(f"{v} {k}" for v, k in by_variant.items() if v)
        lines.append(f"  {shape:<18}{n:>3} column{'s' if n != 1 else ' '}  {n / total:>4.0%}" + (f"  ({split})" if split else ""))
    return "\n".join(lines)


def dump(mix: TerrainMix, path) -> None:
    """Write the config this mix was loaded from, so a run's folder records the terrain it trained on."""
    with open(path, "w") as f:
        yaml.safe_dump(mix.raw, f, sort_keys=False)
