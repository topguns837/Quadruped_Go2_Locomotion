# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Score a policy per terrain type and difficulty row from per-step records (numpy only, no Isaac Sim).

`eval_terrain.py` records one row per control step and robot: the tile under the robot (row, column), whether the
robot is still in its episode, the distance it was commanded and covered that step, and a few quality measures. This
module turns those into one score per (terrain type, row):

* **Crediting.** Every step belongs to the tile the robot is on *at that step*, not the tile it started on, so a walk
  over three tiles scores each of them. A fall belongs to the tile where it happened.
* **Visit.** One robot's time on one tile. Its success is judged on its own: it did not fall and covered at least
  `success_fraction` (the training curriculum's 80%) of the distance commanded while it was there. A visit with under
  `min_commanded_m` commanded (standing, or a corner clipped) is not judged unless the robot fell on it.
* Cells nobody visited are absent (shown as "-" and written as an empty CSV field), never 0.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, fields

import numpy as np

SUCCESS_FRACTION = 0.8
"""Same as `terrain_curriculum_math.UP_FRACTION` (a test keeps the two equal)."""
MIN_COMMANDED_M = 1.0
"""Commanded distance (m) a visit needs before it is judged; the curriculum uses 2 m per whole episode."""
_EPS = 1e-9


@dataclass
class StepRecords:
    """Per control step and robot, all shaped (T, N). `row`/`col` are the tile grid indices under the robot."""

    row: np.ndarray
    col: np.ndarray
    alive: np.ndarray  # False after the robot's episode ended (those steps are ignored)
    commanded_m: np.ndarray  # distance commanded this step (speed x dt)
    covered_m: np.ndarray  # distance covered along the command this step (negative if going the wrong way)
    sq_err: np.ndarray  # squared velocity-tracking error (lin xy + yaw)
    stumble: np.ndarray  # 1 when a foot was pushed sideways this step
    edge: np.ndarray  # number of feet on a step/kerb/gap edge
    clearance: np.ndarray  # mean swing-foot clearance, NaN when no foot was swinging
    torque: np.ndarray  # mean |joint torque|
    fell: np.ndarray  # True at the step a fall (body contact) ended the episode


@dataclass
class CellScore:
    type: str
    row: int
    visits: int
    steps: int
    judged: int
    successes: int
    success_rate: float
    fall_rate: float
    progress: float
    track_rms: float
    stumbles_per_s: float
    edge: float
    clearance: float
    torque: float


def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else math.nan


def score(
    rec: StepRecords, col_types: list[str], dt: float, min_commanded_m: float = MIN_COMMANDED_M,
    success_fraction: float = SUCCESS_FRACTION,
) -> dict[tuple[str, int], CellScore]:
    """One `CellScore` per (terrain type, row) that was visited. `col_types[c]` is the type of tile column c."""
    t, n = rec.alive.shape
    robot = np.broadcast_to(np.arange(n)[None, :], (t, n))
    m = rec.alive.astype(bool)
    row, col, rob = rec.row[m].astype(int), rec.col[m].astype(int), robot[m]
    pick = {name: getattr(rec, name)[m].astype(float) for name in (
        "commanded_m", "covered_m", "sq_err", "stumble", "edge", "clearance", "torque")}
    fell = rec.fell[m].astype(bool)
    if row.size == 0:
        return {}
    ncol = int(col.max()) + 1
    nrow = int(row.max()) + 1
    key = (rob * nrow + row) * ncol + col  # one key per (robot, tile)
    _, visit_of = np.unique(key, return_inverse=True)
    nv = int(visit_of.max()) + 1
    v_cmd = np.bincount(visit_of, pick["commanded_m"], nv)
    v_cov = np.bincount(visit_of, pick["covered_m"], nv)
    v_fell = np.bincount(visit_of, fell.astype(float), nv) > 0
    v_row = np.zeros(nv, dtype=int)
    v_col = np.zeros(nv, dtype=int)
    v_row[visit_of] = row
    v_col[visit_of] = col
    v_judged = (v_cmd >= min_commanded_m - _EPS) | v_fell
    frac = v_cov / np.maximum(v_cmd, 1e-12)
    v_ok = v_judged & ~v_fell & (frac >= success_fraction - _EPS)
    types = np.array([col_types[c] for c in col])
    out: dict[tuple[str, int], CellScore] = {}
    for tname in sorted(set(types)):
        for r in sorted(set(row[types == tname])):
            s = (types == tname) & (row == r)
            vs = np.array([col_types[c] == tname for c in v_col]) & (v_row == r)
            clear = pick["clearance"][s]
            seen = int(vs.sum())
            judged = int((vs & v_judged).sum())
            ok = int((vs & v_ok).sum())
            out[(tname, int(r))] = CellScore(
                type=tname, row=int(r), visits=seen, steps=int(s.sum()), judged=judged, successes=ok,
                success_rate=_ratio(ok, judged), fall_rate=_ratio(float((vs & v_fell).sum()), seen),
                progress=_ratio(float(v_cov[vs].sum()), float(v_cmd[vs].sum())),
                track_rms=float(np.sqrt(pick["sq_err"][s].mean())),
                stumbles_per_s=float(pick["stumble"][s].sum() / (s.sum() * dt)),
                edge=float(pick["edge"][s].mean()),
                clearance=float(np.nanmean(clear)) if np.isfinite(clear).any() else math.nan,
                torque=float(pick["torque"][s].mean()),
            )
    return out


def format_table(cells: dict[tuple[str, int], CellScore], types: list[str], rows: list[int]) -> str:
    """Success rate (% of judged visits) with one line per row and one column per terrain type."""
    width = max(8, max(len(t) for t in types) + 1)
    lines = ["row " + "".join(t.rjust(width) for t in types)]
    for r in rows:
        parts = []
        for t in types:
            c = cells.get((t, r))
            parts.append(("-" if c is None or math.isnan(c.success_rate) else f"{100 * c.success_rate:.0f}%").rjust(width))
        lines.append(f"{r:>3} " + "".join(parts))
    return "\n".join(lines)


def summary_by_type(cells: dict[tuple[str, int], CellScore], types: list[str]) -> dict[str, dict[str, float]]:
    """Per type, pooled over the rows: success rate, fall rate and visits."""
    out = {}
    for t in types:
        mine = [c for c in cells.values() if c.type == t]
        visits = sum(c.visits for c in mine)
        judged = sum(c.judged for c in mine)
        falls = sum(c.fall_rate * c.visits for c in mine if not math.isnan(c.fall_rate))
        out[t] = {
            "success_rate": _ratio(sum(c.successes for c in mine), judged),
            "fall_rate": _ratio(falls, visits),
            "visits": visits,
        }
    return out


def write_csv(path: str, cells: dict[tuple[str, int], CellScore]) -> None:
    """One line per visited cell; missing values (NaN) are written as empty fields."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    names = [f.name for f in fields(CellScore)]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(names)
        for key in sorted(cells, key=lambda k: (k[0], k[1])):
            c = cells[key]
            w.writerow(["" if isinstance(v, float) and math.isnan(v) else v for v in (getattr(c, n) for n in names)])
