# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""``play.py --terrain`` in a real Isaac Sim process, with the committed iter4 model on the Rough play task (no GPU training run).

Checks that the flag puts the robots on the chosen terrain type and that a short play loop runs, that an unknown name is
refused with the list of valid ones, and that ``--list_terrains`` prints them. Each case boots Kit once (about a minute).

Needs Isaac Sim, so it is skipped unless RUN_ISAAC_TESTS=1. Run it in the health-check's testing container (never your main one):
    docker exec -e RUN_ISAAC_TESTS=1 -e PYTHONDONTWRITEBYTECODE=1 quadruped_go2_locomotion_testing \\
        /workspace/isaaclab/_isaac_sim/python.sh -m pytest src/play/tests/test_play_terrain_isaac.py -q -p no:cacheprovider
"""

import os
import subprocess
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PLAY = os.path.join(REPO, "src", "play", "play.py")
MODEL = os.path.join(REPO, "models", "11_18_26_iter4_realistic")

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_ISAAC_TESTS") != "1",
    reason="needs Isaac Sim: set RUN_ISAAC_TESTS=1 and run in the testing container (see the module docstring)",
)


def play(*args: str) -> str:
    cmd = [sys.executable, PLAY, "--headless", "--task", "Quadruped-Locomotion-Go2-Rough-Play", "--checkpoint", MODEL, *args]
    done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=900)
    return done.stdout.replace("\x00", "") + done.stderr.replace("\x00", "")


def test_terrain_puts_robots_on_the_type_and_the_loop_runs():
    with tempfile.TemporaryDirectory() as tmp:
        trace = os.path.join(tmp, "trace.npz")
        out = play("--num_envs", "4", "--terrain", "steps", "--terrain_row", "5", "--trace_out", trace, "--trace_steps", "10")
        assert "--terrain steps: 4 robots on ['steps_down', 'steps_up'], rows [5]" in out, out[-2500:]
        assert os.path.isfile(trace), "the play loop did not run its steps"


def test_robots_are_spread_over_the_difficulty_rows_by_default():
    with tempfile.TemporaryDirectory() as tmp:
        out = play("--num_envs", "4", "--terrain", "gaps", "--trace_out", os.path.join(tmp, "t.npz"), "--trace_steps", "5")
        assert "4 robots on ['gaps'], rows [0, 3, 6, 9]" in out, out[-2500:]


def test_an_unknown_terrain_is_refused_with_the_valid_names():
    out = play("--num_envs", "2", "--terrain", "stairs")
    assert "unknown terrain 'stairs'" in out
    assert "steps_up" in out and "gaps" in out


def test_list_terrains_prints_the_names_and_exits():
    out = play("--num_envs", "2", "--list_terrains")
    assert "--terrain accepts:" in out and "gaps" in out
    assert "difficulty rows 0..9" in out
