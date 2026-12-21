# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Report figures (src/common/report_figures.py): the helpers and that every plot writes a PNG from synthetic data."""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import report_figures as rf  # noqa: E402


def _series(n=3000, seam_every=1000):
    it = np.arange(n)
    reward = 500 + 50 * np.sin(it / 200.0)
    length = np.full(n, 1900.0)
    for s in range(seam_every, n, seam_every):  # batch restarts: a short dip in both
        reward[s : s + 40] = 3.0
        length[s : s + 40] = 22.0
    return {"iteration": it, "Train/mean_reward": reward, "Train/mean_episode_length": length,
            "Curriculum/difficulty": np.clip((it - 1500) / 1000.0, 0, 1), "Loss/value_function": np.abs(reward) / 100}


class HelperTests(unittest.TestCase):
    def test_seam_artifacts_are_found_but_early_learning_is_kept(self):
        s = _series()
        s["Train/mean_episode_length"][:30] = 16.0  # the genuine start of training: robots fall at once
        mask = rf.seam_mask(s["Train/mean_episode_length"], window=150, frac=0.5, keep_first=100)
        self.assertTrue(mask[1000:1040].all() and mask[2000:2040].all())
        self.assertFalse(mask[:100].any())
        self.assertTrue(mask[1040:1140].all())  # the buffers need ~100 iterations to refill
        self.assertFalse(mask[1200:1900].any())

    def test_moving_average_keeps_length_and_ignores_masked_points(self):
        x = np.array([1.0, 1.0, 100.0, 1.0, 1.0])
        out = rf.moving_average(x, 3, mask=np.array([0, 0, 1, 0, 0], dtype=bool))
        self.assertEqual(len(out), 5)
        self.assertTrue(np.all(out < 2.0))

    def test_spectrum_puts_an_every_tick_flip_at_nyquist(self):
        fs = 50.0
        a = np.tile([1.0, -1.0], 400)[:, None] * np.ones((1, 3))
        freq, power = rf.action_spectrum(a, fs)
        self.assertAlmostEqual(freq[np.argmax(power)], fs / 2, delta=0.5)

    def test_spectrum_of_a_slow_wave_has_almost_no_nyquist_power(self):
        fs = 50.0
        t = np.arange(800) / fs
        a = np.sin(2 * np.pi * 1.0 * t)[:, None] * np.ones((1, 3))
        freq, power = rf.action_spectrum(a, fs)
        self.assertLess(power[freq > 20].sum() / power.sum(), 0.01)

    def test_moving_spectrum_reports_the_share_of_power_near_nyquist(self):
        fs = 50.0
        flip = np.tile([1.0, -1.0], 400)[:, None] * np.ones((1, 4)) * 0.5
        wave = np.sin(2 * np.pi * 1.0 * np.arange(800) / fs)[:, None] * np.ones((1, 4)) * 3
        _, _, buzz_share = rf.moving_spectrum(flip, fs)
        _, _, slow_share = rf.moving_spectrum(wave, fs)
        self.assertGreater(buzz_share, 0.8)
        self.assertLess(slow_share, 0.02)

    def test_the_busiest_window_is_where_the_action_changes_most(self):
        a = np.zeros((600, 2))
        a[300:400, 0] = np.tile([1.0, -1.0], 50)
        start = rf.busiest_window(a, 100)
        self.assertTrue(280 <= start <= 320)


class PlotTests(unittest.TestCase):
    def _out(self, name):
        d = tempfile.mkdtemp()
        return os.path.join(d, name)

    def _check(self, path):
        self.assertTrue(os.path.getsize(path) > 5000)

    def test_reward_curve(self):
        out = self._out("r.png")
        rf.plot_iter4_reward(_series(), out, phase2_iter=1500)
        self._check(out)

    def test_curriculum(self):
        out = self._out("c.png")
        rf.plot_iter4_curriculum(_series(), out, phase2_iter=1500)
        self._check(out)

    def test_collapse_handles_a_nine_orders_of_magnitude_drop(self):
        s = _series(2000)
        s["Train/mean_reward"][-1] = -3.6e8
        s["Loss/value_function"][-10:] = np.logspace(3, 33, 10)
        out = self._out("k.png")
        rf.plot_round2_collapse(s, out)
        self._check(out)

    def test_tracking(self):
        t = 1500
        cmd = np.zeros((t, 5))
        cmd[:, 0] = np.where(np.arange(t) % 400 < 200, 0.5, -0.3)
        mk = lambda off: {"command": cmd, "lin_vel_origin_b": cmd[:, :3] * 0.9 + off, "ang_vel_b": np.zeros((t, 3)) + off, "dt": 0.02}  # noqa: E731
        out = self._out("t.png")
        rf.plot_isaac_vs_mujoco(mk(0.0), mk(0.02), out, window_s=30.0, rms={"lin_x": (0.049, 0.051), "lin_y": (0.049, 0.045), "ang_z": (0.195, 0.222)})
        self._check(out)

    def test_buzz(self):
        rng = np.random.default_rng(0)
        n = 1500
        def trace(buzz):
            a = 0.02 * rng.standard_normal((n, 12)).cumsum(0) * 0.05
            if buzz:
                a += (np.tile([1.0, -1.0], n // 2)[:, None] * 0.3)
            obs = np.zeros((n, 47))
            obs[:, 6] = -0.3
            return {"t": 1000 + np.arange(n) * 0.0201, "raw_action": a, "obs": obs}
        out = self._out("b.png")
        rf.plot_buzz(trace(True), trace(False), out)
        self._check(out)


if __name__ == "__main__":
    unittest.main()
