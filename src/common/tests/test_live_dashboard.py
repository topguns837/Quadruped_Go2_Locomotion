# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The live training dashboard (src/common/live_dashboard.py): the 3x3 ``training`` layout. Needs tensorboard (+ torch's writer).

Run in the container: ``python.sh -m pytest src/common/tests/test_live_dashboard.py``.
"""

import importlib.util
import os
import sys

import matplotlib
import pytest

matplotlib.use("Agg")
pytest.importorskip("tensorboard")
torch_tb = pytest.importorskip("torch.utils.tensorboard")

HERE = os.path.dirname(__file__)
spec = importlib.util.spec_from_file_location("live_dashboard", os.path.join(HERE, "..", "live_dashboard.py"))
ld = importlib.util.module_from_spec(spec)
sys.modules["live_dashboard"] = ld
spec.loader.exec_module(ld)

TRACKING = [f"Metrics/base_velocity/{k}" for k in (
    "cmd_lin_vel_x", "actual_lin_vel_x", "cmd_lin_vel_y", "actual_lin_vel_y", "cmd_ang_vel_z", "actual_ang_vel_z",
    "cmd_pitch", "actual_pitch", "cmd_lean", "actual_lean", "cmd_height", "actual_height", "error_vel_xy", "error_vel_yaw")]
BASE = ["Train/mean_reward", "Train/mean_episode_length", "Curriculum/difficulty", "Policy/mean_noise_std"] + TRACKING
ROUGH = BASE + ["Curriculum/terrain_levels/mean"]


def write_logdir(path, tags, steps=5):
    writer = torch_tb.SummaryWriter(str(path))
    for step in range(steps):
        for tag in tags:
            writer.add_scalar(tag, float(step), step)
    writer.close()
    return str(path)


def dashboard(logdir, layout="training"):
    return ld.LiveDashboard(logdir, layout=layout)


def titles(dash):
    return [t for t, _ in dash.panels]


def has_data(dash):
    out = {}
    for title, lines in dash.lines.items():
        out[title] = any(len(line.get_xdata()) for line in lines.values())
    return out


def test_the_training_layout_is_a_3x3_grid_of_nine_panels(tmp_path):
    dash = dashboard(write_logdir(tmp_path, ROUGH))
    assert len(dash.axes) == 9 and len(titles(dash)) == 9
    assert dash.fig.axes[0].get_subplotspec().get_gridspec().get_geometry() == (3, 3)


def test_no_joint_angle_panels_in_the_training_layout(tmp_path):
    dash = dashboard(write_logdir(tmp_path, ROUGH))
    assert not [t for t in titles(dash) if "joint" in t.lower()]
    dash._update(0)
    assert not [t for t in titles(dash) if "joint" in t.lower()]


def test_every_panel_has_data_on_a_rough_run(tmp_path):
    dash = dashboard(write_logdir(tmp_path, ROUGH))
    dash._update(0)
    assert all(has_data(dash).values()), has_data(dash)
    assert "Terrain level (mean)" in titles(dash)


def test_a_flat_run_without_terrain_levels_gets_a_filled_panel_instead_of_an_empty_one(tmp_path):
    dash = dashboard(write_logdir(tmp_path, BASE))
    dash._update(0)
    assert all(has_data(dash).values()), has_data(dash)
    assert "Terrain level (mean)" not in titles(dash)
    assert len(titles(dash)) == 9 and len(set(titles(dash))) == 9


def test_the_slot_switches_when_the_tag_appears_later(tmp_path):
    logdir = write_logdir(tmp_path, BASE)
    dash = dashboard(logdir)
    dash._update(0)
    assert "Terrain level (mean)" not in titles(dash)
    writer = torch_tb.SummaryWriter(logdir)  # a later batch of the same run logs terrain levels
    for step in range(3):
        writer.add_scalar("Curriculum/terrain_levels/mean", float(step), step)
    writer.close()
    dash._update(1)
    assert "Terrain level (mean)" in titles(dash) and all(has_data(dash).values())


def test_an_empty_logdir_does_not_crash_and_still_draws_nine_panels(tmp_path):
    dash = dashboard(str(tmp_path))
    dash._update(0)
    assert len(titles(dash)) == 9


def test_the_all_layout_is_unchanged_for_deploy_and_play(tmp_path):
    dash = dashboard(write_logdir(tmp_path, ROUGH), layout="all")
    assert len(titles(dash)) == len(ld.PANELS) == 13
    assert any("joint" in t.lower() for t in titles(dash))


def test_exclude_panels_still_works_in_the_all_layout(tmp_path):
    dash = ld.LiveDashboard(write_logdir(tmp_path, ROUGH), exclude_panels={"Mean reward"})
    assert "Mean reward" not in titles(dash)


def test_the_picture_fits_a_1080p_screen(tmp_path):
    dash = dashboard(write_logdir(tmp_path, ROUGH))
    dash._update(0)
    out = tmp_path / "d.png"
    dash.fig.savefig(out)
    from matplotlib.image import imread

    h, w = imread(str(out)).shape[:2]
    assert w <= 1850 and h <= 1000
