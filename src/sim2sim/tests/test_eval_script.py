# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""run_sim2sim_eval.sh --profile: the Isaac half of the eval must build the architecture the checkpoint trained with.

Without it play.py builds the default (6-frame, kp50) environment and cannot even load a 47-input checkpoint. Uses the
script's --dry_run, so nothing is launched; needs only bash and a python with pyyaml.
"""

import os
import subprocess
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SCRIPT = os.path.join(REPO, "src", "sim2sim", "run_sim2sim_eval.sh")


def _run(tmp_path, *args):
    ckpt = tmp_path / "model_1.pt"
    ckpt.write_bytes(b"x")
    env = dict(os.environ, PYTHON_SH=sys.executable, ISAACLAB_SH="isaaclab.sh")
    return subprocess.run(
        ["bash", SCRIPT, "--dry_run", "--checkpoint", str(ckpt), "--seeds", "0", "--out_dir", str(tmp_path / "out"), *args],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=60,
    )


def _play_line(out):
    lines = [ln for ln in out.splitlines() if "play.py" in ln]
    assert len(lines) == 1, out
    return lines[0]


def test_profile_forwards_only_the_architecture_overrides_to_play(tmp_path):
    done = _run(tmp_path, "--profile", "iter4_realistic")
    assert done.returncode == 0, done.stderr
    play = _play_line(done.stdout)
    assert "env.observations.policy.history_length=1" in play
    assert "env.scene.robot.actuators.hip_thigh.stiffness=40.0" in play
    assert "env.observations.policy.velocity_commands.params.command_dim=5" in play
    # the PLAY config disables these terms; overriding them would be a Hydra error
    assert "env.rewards." not in play and "env.events." not in play and "env.curriculum." not in play
    # the PLAY config evaluates without observation noise; forwarding the training noise would switch it back on
    assert "noise_amp" not in play


def test_without_a_profile_play_gets_no_extra_overrides(tmp_path):
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr
    assert "env.observations" not in _play_line(done.stdout)


def test_the_stacked_profile_is_forwarded_too(tmp_path):
    done = _run(tmp_path, "--profile", "obs_stacking_with_height")
    assert "env.observations.policy.history_length=6" in _play_line(done.stdout)


def test_an_unknown_profile_fails_before_anything_runs(tmp_path):
    done = _run(tmp_path, "--profile", "no_such_profile")
    assert done.returncode != 0
    assert "no_such_profile" in done.stderr + done.stdout


@pytest.mark.parametrize("flag", ["--dry_run"])
def test_help_mentions_the_new_options(flag):
    out = subprocess.run(["bash", SCRIPT, "--help"], cwd=REPO, capture_output=True, text=True).stdout
    assert "--profile" in out and flag in out


@pytest.mark.parametrize("args", [(), ("--profile", "iter4_realistic")])
def test_a_blind_run_uses_the_blind_play_task(tmp_path, args):
    done = _run(tmp_path, *args)
    assert "--task=Quadruped-Locomotion-Go2-Play " in _play_line(done.stdout)


def test_a_depth_profile_uses_the_vision_play_task_and_its_camera(tmp_path):
    profile = tmp_path / "depth.yaml"
    profile.write_text(
        "experiment_name: e\nrun_dir: r\nnum_phases: 1\nperception: {sensor: d435_front}\n"
        "phases: [{name: a, iterations: 1}]\n"
    )
    done = _run(tmp_path, "--profile", str(profile))
    assert done.returncode == 0, done.stderr
    play = _play_line(done.stdout)
    assert "--task=Quadruped-Locomotion-Go2-Rough-Vision-Play " in play
    assert "env.depth.mount.pitch_deg=23.0" in play
