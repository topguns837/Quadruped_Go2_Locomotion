# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per terrain type and difficulty row scoring (src/play/terrain_scoring.py) -- numpy only, no Isaac Sim.

    python3 -m pytest src/play/tests/test_terrain_scoring.py
"""

import csv
import importlib.util
import math
import os
import sys
import tempfile
import unittest

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import terrain_scoring as ts  # noqa: E402

DT = 0.02
TYPES = ["flat", "steps"]  # column 0 -> flat, column 1 -> steps


def records(rows, cols, commanded=0.2, covered=None, steps=None, fell_last=False, alive=None):
    """One robot walking: tile (rows[t], cols[t]) at each of T steps."""
    t = len(rows)
    covered = commanded if covered is None else covered
    z = np.zeros((t, 1))
    full = lambda v: np.full((t, 1), v, dtype=float)  # noqa: E731
    fell = np.zeros((t, 1), dtype=bool)
    if fell_last:
        fell[-1, 0] = True
    return ts.StepRecords(
        row=np.array(rows)[:, None], col=np.array(cols)[:, None],
        alive=np.ones((t, 1), dtype=bool) if alive is None else np.asarray(alive)[:, None],
        commanded_m=full(commanded), covered_m=full(covered), sq_err=full(0.04), stumble=z.copy(), edge=z.copy(),
        clearance=full(0.05), torque=full(2.0), fell=fell,
    )


class CreditingTests(unittest.TestCase):
    def test_a_walk_over_two_tiles_credits_each_tile_with_its_own_steps(self):
        rec = records([0] * 10 + [0] * 10, [0] * 10 + [1] * 10)
        cells = ts.score(rec, TYPES, dt=DT, min_commanded_m=1.0)
        self.assertEqual(cells[("flat", 0)].steps, 10)
        self.assertEqual(cells[("steps", 0)].steps, 10)
        self.assertEqual(cells[("flat", 0)].visits, 1)
        self.assertEqual(cells[("steps", 0)].visits, 1)

    def test_steps_after_the_robot_is_gone_are_ignored(self):
        rec = records([0] * 10, [0] * 10, alive=[True] * 4 + [False] * 6)
        self.assertEqual(ts.score(rec, TYPES, dt=DT)[("flat", 0)].steps, 4)

    def test_two_columns_of_one_type_merge_into_one_cell(self):
        rec = records([2] * 6, [0, 0, 0, 2, 2, 2])
        cells = ts.score(rec, ["flat", "steps", "flat"], dt=DT)
        self.assertEqual(cells[("flat", 2)].steps, 6)
        self.assertEqual(cells[("flat", 2)].visits, 2)  # two separate tiles


class SuccessRuleTests(unittest.TestCase):
    def _success(self, fraction):
        # 100 steps x 0.04 m = 4 m commanded
        rec = records([0] * 100, [0] * 100, commanded=0.04, covered=0.04 * fraction)
        return ts.score(rec, TYPES, dt=DT, min_commanded_m=1.0)[("flat", 0)].success_rate

    def test_80_percent_of_the_commanded_distance_passes_79_fails(self):
        self.assertEqual(self._success(0.80), 1.0)
        self.assertEqual(self._success(0.79), 0.0)

    def test_falling_fails_the_visit_even_after_good_progress(self):
        rec = records([0] * 100, [0] * 100, commanded=0.04, covered=0.04, fell_last=True)
        cell = ts.score(rec, TYPES, dt=DT, min_commanded_m=1.0)[("flat", 0)]
        self.assertEqual(cell.success_rate, 0.0)
        self.assertEqual(cell.fall_rate, 1.0)

    def test_a_fall_is_credited_to_the_tile_where_it_happened(self):
        rec = records([0] * 20, [0] * 10 + [1] * 10, commanded=0.1, fell_last=True)
        cells = ts.score(rec, TYPES, dt=DT, min_commanded_m=0.5)
        self.assertEqual(cells[("steps", 0)].fall_rate, 1.0)
        self.assertEqual(cells[("flat", 0)].fall_rate, 0.0)

    def test_a_visit_with_little_commanded_distance_is_not_judged(self):
        rec = records([0] * 10, [0] * 10, commanded=0.0, covered=0.0)
        cell = ts.score(rec, TYPES, dt=DT, min_commanded_m=1.0)[("flat", 0)]
        self.assertTrue(math.isnan(cell.success_rate))
        self.assertEqual(cell.visits, 1)
        self.assertEqual(cell.steps, 10)

    def test_the_thresholds_match_the_training_curriculum(self):
        try:
            import torch  # noqa: F401
        except Exception:  # noqa: BLE001
            self.skipTest("needs torch")
        path = os.path.join(_HERE, "..", "..", "env", "quadruped_go2_locomotion", "mdp", "terrain_curriculum_math.py")
        spec = importlib.util.spec_from_file_location("tcm", path)
        tcm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tcm)
        self.assertEqual(ts.SUCCESS_FRACTION, tcm.UP_FRACTION)


class MetricsTests(unittest.TestCase):
    def test_per_step_metrics_are_averaged_over_the_credited_steps(self):
        rec = records([0] * 50, [0] * 50, commanded=0.04)
        rec.stumble[:10] = 1.0
        cell = ts.score(rec, TYPES, dt=DT)[("flat", 0)]
        self.assertAlmostEqual(cell.track_rms, 0.2)  # sqrt(0.04)
        self.assertAlmostEqual(cell.torque, 2.0)
        self.assertAlmostEqual(cell.clearance, 0.05)
        self.assertAlmostEqual(cell.stumbles_per_s, 10 / (50 * DT))

    def test_clearance_ignores_steps_without_a_value(self):
        rec = records([0] * 4, [0] * 4)
        rec.clearance[:] = np.array([[0.1], [np.nan], [0.3], [np.nan]])
        self.assertAlmostEqual(ts.score(rec, TYPES, dt=DT)[("flat", 0)].clearance, 0.2)

    def test_unvisited_cells_are_missing_not_zero(self):
        rec = records([0] * 10, [0] * 10)
        cells = ts.score(rec, TYPES, dt=DT)
        self.assertNotIn(("steps", 3), cells)
        table = ts.format_table(cells, TYPES, rows=[0, 3])
        row3 = [ln for ln in table.splitlines() if ln.strip().startswith("3")][0]
        self.assertIn("-", row3)
        self.assertNotIn("0%", row3)


class OutputTests(unittest.TestCase):
    def test_table_shows_percent_success_by_row_and_type(self):
        rec = records([0] * 100, [0] * 100, commanded=0.04)
        table = ts.format_table(ts.score(rec, TYPES, dt=DT, min_commanded_m=1.0), TYPES, rows=[0])
        self.assertIn("flat", table)
        self.assertIn("100%", table)

    def test_csv_round_trip_leaves_missing_values_empty(self):
        rec = records([0] * 10, [0] * 10, commanded=0.0)
        cells = ts.score(rec, TYPES, dt=DT)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x", "out.csv")
            ts.write_csv(path, cells)
            rows = list(csv.DictReader(open(path)))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["type"], "flat")
        self.assertEqual(rows[0]["row"], "0")
        self.assertEqual(rows[0]["success_rate"], "")
        self.assertEqual(rows[0]["visits"], "1")

    def test_summary_per_type_pools_the_rows(self):
        rec = records([0] * 100 + [5] * 100, [0] * 200, commanded=0.04)
        out = ts.summary_by_type(ts.score(rec, TYPES, dt=DT, min_commanded_m=1.0), TYPES)
        self.assertEqual(out["flat"]["success_rate"], 1.0)
        self.assertTrue(math.isnan(out["steps"]["success_rate"]))


if __name__ == "__main__":
    unittest.main()
