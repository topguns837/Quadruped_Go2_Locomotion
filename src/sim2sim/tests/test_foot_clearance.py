# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for src/sim2sim/foot_clearance.py: the metric maths on synthetic feet, and (when mujoco and the fetched
Menagerie model are present) the forward kinematics on the default stance."""

import importlib.util
import os

import numpy as np
import pytest

SIM2SIM = os.path.join(os.path.dirname(__file__), "..")
_spec = importlib.util.spec_from_file_location("foot_clearance", os.path.join(SIM2SIM, "foot_clearance.py"))
fc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fc)

DT = 0.02
R = fc.FOOT_RADIUS


def _rot_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _identity_rot(T):
    return np.tile(np.eye(3), (T, 4, 1, 1))


def _pos(T, z=R):
    pos = np.zeros((T, 4, 3))
    pos[:, :, 2] = z
    return pos


class TestContactPointSpeed:
    def test_a_foot_rolling_without_slipping_has_zero_contact_speed(self):
        T, omega = 60, 3.0
        t = np.arange(T) * DT
        pos = _pos(T)
        pos[:, :, 0] = (R * omega * t)[:, None]  # centre advances r*w: pure rolling about y
        rot = np.stack([np.stack([_rot_y(omega * ti)] * 4) for ti in t])
        speed = fc.contact_point_speed(pos, rot, DT)
        assert speed[2:-2].max() < 1e-3
        # without the correction the same foot would look like it slides at r*w = 0.066 m/s
        assert np.gradient(pos[:, 0, 0], DT)[5] == pytest.approx(R * omega, rel=1e-6)

    def test_a_foot_sliding_without_rotating_has_the_full_speed(self):
        T = 60
        pos = _pos(T)
        pos[:, :, 1] = (0.4 * np.arange(T) * DT)[:, None]
        speed = fc.contact_point_speed(pos, _identity_rot(T), DT)
        assert speed[2:-2] == pytest.approx(0.4, abs=1e-6)

    def test_a_planted_foot_has_zero_speed(self):
        speed = fc.contact_point_speed(_pos(30), _identity_rot(30), DT)
        assert np.allclose(speed, 0.0)


class TestRewardTwins:
    def test_clearance_zero_when_planted_or_lifted_and_one_when_scuffing(self):
        z = np.array([[R, 0.07, 0.12, R]])
        v = np.array([[0.0, 2.0, 2.0, 5.0]])
        out = fc.swing_clearance_value(z, v, **fc.CLEARANCE)
        assert out[0] == pytest.approx(0.25, abs=1e-3)  # only the last foot (low and fast) is penalised

    def test_foot_lift_is_neutral_for_planted_feet_and_saturates_when_lifted(self):
        z = np.array([[R, R, 0.2, 0.2]])
        down = np.array([[True, True, False, False]])
        assert fc.foot_lift_value(z, down, **fc.LIFT_NEW)[0] == pytest.approx(1.0)
        # an airborne foot hugging the floor scores low with the repaired settings, ~0.92 with iter4's
        z = np.array([[R] * 4])
        up = np.array([[False] * 4])
        assert fc.foot_lift_value(z, up, **fc.LIFT_OLD)[0] > 0.9
        assert fc.foot_lift_value(z, up, **fc.LIFT_NEW)[0] < 0.25  # exp(-0.048 / 0.03) = 0.202


class TestSwingDetection:
    def test_runs_cut_by_the_window_or_by_a_non_moving_step_are_dropped(self):
        down = np.ones((20, 4), bool)
        down[5:9, 0] = False  # a clean 4-step swing on foot 0
        down[0:3, 1] = False  # starts at the window edge: unknown length
        down[12:16, 2] = False  # swing that crosses a step where nothing is commanded
        valid = np.ones(20, bool)
        valid[14] = False
        assert list(fc.air_runs(down, valid)) == [(0, 5, 9)]


def _trace(T=300, swing_z=0.05, fell_at=None):
    """One foot (FL) stepping in a 10-step cycle with the given apex; the rest planted. Commanded forward."""
    pos = _pos(T)
    force = np.full((T, 4), 50.0)
    for k in range(0, T - 10, 10):
        force[k + 3 : k + 8, 0] = 0.0  # 5 airborne steps (100 ms)
        pos[k + 3 : k + 8, 0, 2] = swing_z
    fell = np.zeros(T, bool)
    if fell_at is not None:
        fell[fell_at:] = True
    cmd = np.zeros((T, 5))
    cmd[:, 0] = 0.5
    return {"dt": np.array(DT), "foot_force": force, "fell": fell, "command": cmd}, pos


class TestAnalyse:
    def test_a_dragging_gait_scores_worse_than_a_clean_one(self):
        rot = _identity_rot(300)
        lo, pos_lo = _trace(swing_z=R + 0.01)
        hi, pos_hi = _trace(swing_z=0.09)
        for p in (pos_lo, pos_hi):  # move the swinging foot forward so it has speed
            p[:, 0, 0] = np.cumsum(np.where(np.arange(300) % 10 >= 3, 0.01, 0.0))
        a_lo, a_hi = fc.analyse(lo, pos_lo, rot), fc.analyse(hi, pos_hi, rot)
        assert a_lo["swing_apex_clearance_cm_median"] == pytest.approx(1.0, abs=0.2)
        assert a_hi["swing_apex_clearance_cm_median"] == pytest.approx(6.8, abs=0.2)
        assert a_lo["swings_below_4cm"] == 1.0 and a_hi["swings_below_4cm"] == 0.0
        assert a_lo["value_foot_swing_clearance"] > a_hi["value_foot_swing_clearance"]
        assert a_lo["swing_time_ms_median"] == pytest.approx(100.0)

    def test_weight_for_budget_scales_the_penalty_to_the_budget(self):
        tr, pos = _trace(swing_z=R + 0.01)
        pos[:, 0, 0] = np.cumsum(np.where(np.arange(300) % 10 >= 3, 0.01, 0.0))
        a = fc.analyse(tr, pos, _identity_rot(300), budget=2.0)
        assert a["value_foot_swing_clearance"] * -a["weight_for_budget"] == pytest.approx(2.0)

    def test_fallen_steps_are_excluded(self):
        tr, pos = _trace(fell_at=150)
        a = fc.analyse(tr, pos, _identity_rot(300))
        assert a["steps"] == 150 - fc.SKIP_STEPS

    def test_a_standing_command_is_not_scored(self):
        tr, pos = _trace()
        tr["command"][:] = 0.0
        tr["command"][:, 3] = 0.4  # pitch only
        a = fc.analyse(tr, pos, _identity_rot(300))
        assert a["moving_fraction"] == 0.0
        assert a["value_foot_swing_clearance"] == 0.0


class TestLoadTrace:
    def test_missing_fields_are_named(self, tmp_path):
        np.savez(tmp_path / "t.npz", dt=0.02, joint_pos=np.zeros((3, 12)))
        with pytest.raises(ValueError, match="lacks"):
            fc.load_trace(str(tmp_path / "t.npz"))


MENAGERIE = os.path.join(SIM2SIM, "mujoco", "menagerie", "unitree_go2", "go2.xml")


@pytest.mark.skipif(not os.path.isfile(MENAGERIE), reason="MuJoCo Menagerie Go2 not fetched")
def test_forward_kinematics_of_the_default_stance():
    mujoco = pytest.importorskip("mujoco")
    if not hasattr(mujoco, "MjSpec"):  # with src/sim2sim on sys.path, "mujoco" can be the repo's own src/sim2sim/mujoco dir
        pytest.skip("the real mujoco package is not installed here")
    names = [f"{leg}_{j}_joint" for j in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]
    default = {"hip": (0.1, -0.1, 0.1, -0.1), "thigh": (0.8, 0.8, 1.0, 1.0), "calf": (-1.5,) * 4}
    q = np.array([v for j in ("hip", "thigh", "calf") for v in default[j]])

    def feet(root_z):
        trace = {
            "joint_names": np.array(names),
            "joint_pos": np.tile(q, (2, 1)),
            "root_pos": np.tile([0.0, 0.0, root_z], (2, 1)),
            "root_quat": np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        }
        return fc.foot_kinematics(trace)

    pos, rot, radii = feet(0.337)
    assert pos.shape == (2, 4, 3) and rot.shape == (2, 4, 3, 3)
    assert radii == pytest.approx(R, abs=1e-3)
    # (the bare default pose is not exactly level at 0.337 m, so feet are within a few cm of the floor, not at it; the real
    # traces' planted feet sit at 2.2 cm, checked in the module docs)
    assert np.all((pos[0, :, 2] > R) & (pos[0, :, 2] < 0.07))
    assert pos[0, 0, 2] == pytest.approx(pos[0, 1, 2], abs=1e-6)  # FL / FR mirror each other
    assert pos[0, 2, 2] == pytest.approx(pos[0, 3, 2], abs=1e-6)  # RL / RR
    assert pos[0, 0, 0] > pos[0, 2, 0] and pos[0, 0, 1] > pos[0, 1, 1]  # FL is front-left of RL and FR
    # raising the root moves every foot up by exactly that much
    up = feet(0.437)[0]
    assert up[0, :, 2] - pos[0, :, 2] == pytest.approx(0.1, abs=1e-9)
