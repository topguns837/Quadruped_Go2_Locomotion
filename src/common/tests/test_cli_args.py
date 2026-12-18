# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""cli_args: RSL-RL CLI arguments override the agent config; Hydra's run dir is redirected under logs/."""

import argparse
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
cli_args = pytest.importorskip("cli_args")


def agent(**kw):
    base = dict(seed=1, resume=False, load_run=".*", load_checkpoint="model_.*.pt", run_name="", logger="tensorboard",
                wandb_project="", neptune_project="")
    base.update(kw)
    return SimpleNamespace(**base)


def args(**kw):
    base = dict(seed=None, resume=None, load_run=None, checkpoint=None, run_name=None, logger=None,
                log_project_name=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_no_arguments_leave_the_config_untouched():
    cfg = cli_args.update_rsl_rl_cfg(agent(), args())
    assert (cfg.seed, cfg.resume, cfg.logger) == (1, False, "tensorboard")


def test_every_override_is_applied():
    cfg = cli_args.update_rsl_rl_cfg(
        agent(), args(seed=7, resume=True, load_run="run_a", checkpoint="model_5.pt", run_name="x", logger="neptune",
                      log_project_name="proj"))
    assert (cfg.seed, cfg.resume, cfg.load_run, cfg.load_checkpoint, cfg.run_name) == (7, True, "run_a", "model_5.pt", "x")
    assert cfg.logger == "neptune" and cfg.wandb_project == "proj" and cfg.neptune_project == "proj"


def test_seed_minus_one_draws_a_random_seed():
    a = args(seed=-1)
    cfg = cli_args.update_rsl_rl_cfg(agent(), a)
    assert 0 <= cfg.seed <= 10000 and a.seed == cfg.seed


def test_project_name_is_ignored_for_other_loggers():
    cfg = cli_args.update_rsl_rl_cfg(agent(), args(log_project_name="proj"))
    assert cfg.wandb_project == ""


def test_add_rsl_rl_args_registers_the_training_flags():
    parser = argparse.ArgumentParser()
    cli_args.add_rsl_rl_args(parser)
    ns = parser.parse_args(["--resume", "--load_run", "r", "--checkpoint", "c.pt", "--logger", "tensorboard"])
    assert ns.resume and ns.load_run == "r" and ns.checkpoint == "c.pt" and ns.logger == "tensorboard"


def test_hydra_run_dir_is_redirected_unless_given():
    out = cli_args.with_hydra_log_dir(["env.a=1"])
    assert out[0] == "env.a=1" and out[-1].startswith("hydra.run.dir=logs/hydra/")
    explicit = ["hydra.run.dir=/tmp/x", "env.a=1"]
    assert cli_args.with_hydra_log_dir(explicit) == explicit


# -- the live camera window flags ------------------------------------------------------------------------------------
def camera_parser():
    parser = argparse.ArgumentParser()
    cli_args.add_camera_feed_args(parser)
    return parser


def test_camera_feed_flags_default_to_off():
    ns = camera_parser().parse_args([])
    assert ns.camera_feed is False
    assert (ns.camera_env, ns.camera_feed_hz) == (0, 50.0)  # the sim steps at 50 Hz: every step
    assert ns.camera_feed_raw is False  # the window shows what the sensor model gives, unless asked for the clean render
    assert ns.camera_feed_dir == "/tmp/camera_feed"


def test_camera_feed_raw_flag_shows_the_clean_render():
    assert camera_parser().parse_args(["--camera_feed", "--camera_feed_raw"]).camera_feed_raw is True


def test_camera_feed_flags_parse():
    ns = camera_parser().parse_args(
        ["--camera_feed", "--camera_env", "3", "--camera_feed_hz", "5", "--camera_feed_dir", "/tmp/x"]
    )
    assert (ns.camera_feed, ns.camera_env, ns.camera_feed_hz, ns.camera_feed_dir) == (True, 3, 5.0, "/tmp/x")


def test_viewer_command_runs_the_system_python_on_the_viewer_script():
    cmd = cli_args.camera_viewer_command("/tmp/x")
    assert cmd[0] == "/usr/bin/python3"
    assert cmd[1].endswith(os.path.join("common", "camera_viewer.py"))
    assert cmd[2:] == ["--camera_feed_dir", "/tmp/x"]


def test_viewer_environment_drops_the_isaac_python_paths():
    env = cli_args.camera_viewer_env({"PYTHONPATH": "a", "LD_LIBRARY_PATH": "b", "DISPLAY": ":1", "HOME": "/h"})
    assert env == {"DISPLAY": ":1", "HOME": "/h"}


def test_no_viewer_is_launched_without_a_display(monkeypatch, capsys):
    monkeypatch.delenv("DISPLAY", raising=False)
    assert cli_args.launch_camera_viewer("/tmp/x") is None
    assert "camera_viewer.py" in capsys.readouterr().out  # tells the user how to open it themselves
