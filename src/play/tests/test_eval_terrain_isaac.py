# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""eval_terrain.py end to end in Isaac Sim (opt in: RUN_ISAAC_TESTS=1, run inside the testing container).

Runs the script as its own process (a second simulator in one process hangs Kit) on the committed obs-stacking model:
the first 4 terrain columns x rows 0 and 2 x 2 robots, then checks the CSV.
"""

import csv
import os
import subprocess
import sys
import tempfile

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("RUN_ISAAC_TESTS") != "1", reason="set RUN_ISAAC_TESTS=1 (Isaac Sim)")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODEL = os.path.join(REPO, "models", "11_24_26_obs_stacking_with_height")


def test_the_course_runs_fills_every_cell_and_the_flat_start_is_solved():
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "cells.csv")
        run = subprocess.run(
            [sys.executable, os.path.join(REPO, "src", "play", "eval_terrain.py"), "--headless", "--checkpoint", MODEL,
             "--max_cols", "4", "--rows", "0,2", "--reps", "2", "--out", out],
            cwd=REPO, capture_output=True, text=True, timeout=900,
        )
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        cells = {(r["type"], int(r["row"])): r for r in csv.DictReader(open(out))}
    types = {t for t, _ in cells}
    assert "flat" in types and len(types) >= 2  # the first columns hold more than one terrain type
    assert set(cells) == {(t, r) for t in types for r in (0, 2)}  # every requested cell is filled, no other row leaks in
    for r in cells.values():
        assert int(r["visits"]) >= 2 and int(r["steps"]) > 100
    assert float(cells[("flat", 0)]["success_rate"]) >= 0.9
    assert float(cells[("flat", 0)]["fall_rate"]) == 0.0
