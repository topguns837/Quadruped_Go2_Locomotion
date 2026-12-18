# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The torch twin of depth_math (sensor noise on a batch, and the frame-rate/latency stream) against the numpy original.

Needs torch but not Isaac Sim's Kit, so it runs with Isaac's python:
    $ISAACLAB_ROOT/_isaac_sim/python.sh -m pytest src/common/tests/test_depth_math_torch.py
The host python has no torch, so there the file is skipped.
"""

import os
import sys
import unittest

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - host python
    torch = None

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import depth_math as dm  # noqa: E402

if torch is not None:
    import depth_math_torch as dt  # noqa: E402

FX, B = 240.121826, 0.049968
PARAMS = dict(
    fx=FX, baseline_m=B, disparity_px=0.08, subpixel_steps=32, dropout_1m=0.12, dropout_exp=2.8, noise_corr_px=1.4,
    occlusion_margin_px=1.3, shadow_max_width_px=20, near=0.28, far=2.0, sensor_width=480,
)
OFF = dict(disparity_px=0.0, subpixel_steps=0, dropout_1m=0.0, shadow_max_width_px=0, occlusion_margin_px=None)
NP_KEYS = ("fx", "baseline_m", "disparity_px", "subpixel_steps", "dropout_1m", "dropout_exp", "noise_corr_px",
           "occlusion_margin_px", "shadow_max_width_px", "near", "far", "sensor_width")


def gen(seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def scene(n=1):
    """A 60x106 image: a floor ramp from 0.5 m to 1.9 m with a near box (0.7 m) on the left."""
    ramp = np.linspace(0.5, 1.9, 60)[:, None] * np.ones((1, 106))
    ramp[10:40, 5:30] = 0.7
    return np.broadcast_to(ramp, (n, 60, 106)).astype(np.float32).copy()


@unittest.skipIf(torch is None, "needs torch")
class SensorNoiseTests(unittest.TestCase):
    def run_t(self, depth, generator=None, **overrides):
        p = {**PARAMS, **overrides}
        out = dt.apply_sensor_noise(torch.as_tensor(depth), generator=generator or gen(), **p)
        return out.numpy()

    def test_everything_off_is_just_the_range_clip(self):
        d = scene(2)
        d[0, 0, 0], d[0, 0, 1], d[0, 0, 2], d[0, 0, 3] = 0.1, 5.0, np.inf, np.nan
        got = self.run_t(d, **OFF)
        want = dm.clip_range(d, 0.28, 2.0)
        np.testing.assert_allclose(got, want, atol=1e-6)
        self.assertEqual(got.dtype, np.float32)

    def test_quantization_only_matches_numpy_exactly(self):
        d = scene(1)
        got = self.run_t(d, **{**OFF, "subpixel_steps": 32})
        want = dm.apply_sensor_noise(d, rng=np.random.default_rng(0), **{**PARAMS, **OFF, "subpixel_steps": 32})
        np.testing.assert_allclose(got, want, atol=2e-4)

    def test_shadow_only_matches_numpy_exactly(self):
        d = scene(3)
        got = self.run_t(d, **{**OFF, "shadow_max_width_px": 20})
        want = np.stack([dm.apply_sensor_noise(f, rng=np.random.default_rng(0), **{**PARAMS, **OFF, "shadow_max_width_px": 20}) for f in d])
        np.testing.assert_array_equal(got == 0, want == 0)
        np.testing.assert_allclose(got, want, atol=1e-6)
        self.assertTrue((got == 0).any())  # the box really casts a shadow

    def test_a_flat_floor_slope_casts_no_shadow(self):
        d = scene(1)
        d[:, 10:40, 5:30] = np.linspace(0.5, 1.9, 60)[10:40, None]  # no box
        got = self.run_t(d, **{**OFF, "shadow_max_width_px": 20})
        self.assertEqual(int((got == 0).sum()), 0)

    def test_noise_grows_with_distance_squared_like_the_formula(self):
        for z in (0.6, 1.0, 1.8):
            d = np.full((400, 8, 8), z, dtype=np.float32)
            out = self.run_t(d, **{**OFF, "disparity_px": 0.08})
            measured = out.std()
            formula = dm.axial_sigma(z, 0.08, FX, B)
            self.assertAlmostEqual(measured / formula, 1.0, delta=0.1, msg=f"z={z}")

    def test_noise_is_independent_per_frame_and_per_pixel(self):
        out = self.run_t(np.full((2, 20, 20), 1.0, dtype=np.float32), **{**OFF, "disparity_px": 0.1})
        self.assertGreater(float(np.abs(out[0] - out[1]).mean()), 0.0)
        self.assertGreater(float(out[0].std()), 0.0)

    def test_the_same_generator_seed_gives_the_same_frame(self):
        d = scene(2)
        np.testing.assert_array_equal(self.run_t(d, generator=gen(3)), self.run_t(d, generator=gen(3)))
        self.assertFalse(np.array_equal(self.run_t(d, generator=gen(3)), self.run_t(d, generator=gen(4))))

    def test_flat_dropout_fraction_matches_the_setting(self):
        d = np.full((200, 30, 30), 1.0, dtype=np.float32)
        out = self.run_t(d, **{**OFF, "dropout_1m": 0.1, "dropout_exp": 0.0})
        self.assertAlmostEqual(float((out == 0).mean()), 0.1, delta=0.01)

    def test_dropout_follows_the_power_law_by_distance(self):
        rows = (np.linspace(0.4, 2.0, 60)[:, None] * np.ones((1, 106))).astype(np.float32)
        d = np.broadcast_to(rows, (200, 60, 106)).copy()
        out = self.run_t(d, **{**OFF, "dropout_1m": 0.12, "dropout_exp": 2.9})
        hole = (out == 0).mean(axis=(0, 2))
        z = rows[:, 0]
        want = np.clip(0.12 * z**2.9, 0, 1)
        for lo, hi in ((0.6, 0.9), (0.9, 1.2), (1.2, 1.5), (1.5, 1.8)):
            sel = (z >= lo) & (z < hi)
            self.assertAlmostEqual(float(hole[sel].mean()), float(want[sel].mean()), delta=0.03, msg=f"{lo}-{hi} m")

    def test_speckle_holes_are_isolated_pixels(self):
        d = np.full((60, 60, 106), 1.0, dtype=np.float32)
        hole = self.run_t(d, **{**OFF, "dropout_1m": 0.03, "dropout_exp": 0.0}) == 0
        right = (hole[:, :, :-1] & hole[:, :, 1:]).sum() / hole[:, :, :-1].sum()
        self.assertLess(float(right), 0.08)

    def test_the_depth_error_is_smooth_and_keeps_its_size(self):
        d = np.full((300, 40, 60), 1.5, dtype=np.float32)
        sigma = float(dm.axial_sigma(1.5, 0.08, FX, B))
        for corr, lo, hi in ((0.0, -0.05, 0.05), (1.4, 0.75, 1.0)):
            e = self.run_t(d, **{**OFF, "disparity_px": 0.08, "noise_corr_px": corr}) - 1.5
            self.assertAlmostEqual(float(e.std()), sigma, delta=0.08 * sigma, msg=f"corr {corr}")
            lag1 = float((e[..., :-1] * e[..., 1:]).mean() / e.var())
            self.assertTrue(lo < lag1 < hi, msg=f"corr {corr}: lag-1 correlation {lag1:.2f}")

    def test_smooth_noise_matches_numpy_statistics(self):
        for sigma in (0.0, 1.4):
            t = dt.smooth_noise((2000, 20, 30), sigma, gen(1)).numpy()
            n = dm.smooth_noise((2000, 20, 30), sigma, np.random.default_rng(1))
            for lag in (1, 3):
                got = float((t[..., :-lag] * t[..., lag:]).mean())
                self.assertAlmostEqual(got, float((n[..., :-lag] * n[..., lag:]).mean()), delta=0.04, msg=f"{sigma} lag {lag}")
            self.assertAlmostEqual(float(t.std(axis=0)[0, 0]), 1.0, delta=0.06)

    def test_a_dead_mask_removes_exactly_those_pixels(self):
        d = np.full((2, 20, 30), 1.0, dtype=np.float32)
        mask = np.zeros((2, 20, 30), bool)
        mask[1, 5:12, 3:20] = True
        out = dt.apply_sensor_noise(torch.as_tensor(d), generator=gen(), dead_mask=torch.as_tensor(mask),
                                    **{**PARAMS, **OFF}).numpy()
        np.testing.assert_array_equal(out == 0, mask)

    def test_a_dead_mask_of_the_wrong_shape_is_refused(self):
        with self.assertRaises(ValueError):
            dt.apply_sensor_noise(torch.as_tensor(scene(2)), generator=gen(), dead_mask=torch.zeros(2, 4, 4, dtype=torch.bool),
                                  **PARAMS)

    def test_dropout_probability_matches_numpy_exactly(self):
        z = np.random.default_rng(0).uniform(0.0, 2.5, (3, 8, 9)).astype(np.float32)
        z[0, 0, 0], z[0, 0, 1] = np.nan, 0.0
        got = dt.dropout_probability(torch.as_tensor(z), 0.12, 2.9, 1.7).numpy()
        np.testing.assert_allclose(got, dm.dropout_probability(z, 0.12, 2.9, 1.7), atol=1e-6)

    def test_occlusion_matches_numpy_exactly(self):
        z = np.random.default_rng(1).uniform(0.3, 2.0, (4, 20, 106)).astype(np.float32)
        got = dt.occlusion_mask(torch.as_tensor(z), 53.0, 0.049968, 1.3).numpy()
        np.testing.assert_array_equal(got, dm.occlusion_mask(z, 53.0, 0.049968, 1.3))
        self.assertTrue(got.any() and not got.all())

    def test_a_column_exactly_at_the_band_edge_is_visible(self):
        got = dt.occlusion_mask(torch.full((1, 12), 1.0), 50.0, 0.1, 0.0).numpy()
        self.assertEqual(got[0].tolist(), [True] * 5 + [False] * 7)

    def test_occlusion_band_through_the_whole_pipeline(self):
        z = np.full((2, 6, 106), 1.0, dtype=np.float32)
        out = self.run_t(z, **{**OFF, "occlusion_margin_px": 1.3})
        band = 240.121826 * 106 / 480 * B / 1.0 + 1.3
        n = int(np.ceil(band))
        self.assertTrue((out[:, :, :n] == 0).all())
        self.assertTrue((out[:, :, n:] > 0).all())

    def test_a_per_env_dropout_scale_tensor(self):
        d = np.full((3, 60, 60), 1.0, dtype=np.float32)
        scale = torch.tensor([0.0, 1.0, 3.0])
        fr = np.zeros(3)
        for i in range(30):
            out = dt.apply_sensor_noise(torch.as_tensor(d), generator=gen(i), dropout_scale=scale,
                                        **{**PARAMS, **OFF, "dropout_1m": 0.1, "dropout_exp": 0.0}).numpy()
            fr += (out == 0).mean(axis=(1, 2)) / 30
        self.assertEqual(float(fr[0]), 0.0)
        self.assertAlmostEqual(float(fr[1]), 0.1, delta=0.02)
        self.assertAlmostEqual(float(fr[2]), 0.3, delta=0.03)

    def test_a_scale_of_the_wrong_length_is_refused(self):
        with self.assertRaises(ValueError):
            dt.apply_sensor_noise(torch.as_tensor(scene(3)), generator=gen(), dropout_scale=torch.ones(2), **PARAMS)

    def test_noise_does_not_push_pixels_outside_the_range(self):
        d = np.full((50, 10, 10), 1.99, dtype=np.float32)
        out = self.run_t(d, **{**OFF, "disparity_px": 0.3})
        self.assertTrue(((out == 0) | ((out >= 0.28) & (out <= 2.0))).all())

    def test_missing_depth_stays_missing(self):
        d = scene(1)
        d[:, 20:25, 50:60] = 0.0
        out = self.run_t(d)
        self.assertTrue((out[:, 20:25, 50:60] == 0).all())

    def test_bad_settings_are_refused(self):
        d = torch.as_tensor(scene(1))
        for bad in ({"near": 2.0, "far": 1.0}, {"dropout_1m": 1.5}, {"shadow_max_width_px": -1}, {"noise_corr_px": -1.0},
                    {"dropout_exp": -1.0}, {"occlusion_margin_px": -1.0}, {"sensor_width": 0}):
            with self.assertRaises(ValueError):
                dt.apply_sensor_noise(d, generator=gen(), **{**PARAMS, **bad})

    def test_it_matches_the_numpy_pipeline_statistically(self):
        d = scene(64)
        got = self.run_t(d)
        want = np.stack([dm.apply_sensor_noise(f, rng=np.random.default_rng(i), **PARAMS) for i, f in enumerate(d)])
        self.assertAlmostEqual(float((got == 0).mean()), float((want == 0).mean()), delta=0.01)
        both = (got > 0) & (want > 0)
        self.assertAlmostEqual(float(got[both].std()), float(want[both].std()), delta=0.02)
        self.assertAlmostEqual(float(got[both].mean()), float(want[both].mean()), delta=0.01)


@unittest.skipIf(torch is None, "needs torch")
class DeadPatchTests(unittest.TestCase):
    def masks(self, n=600, **kw):
        return dt.dead_patch_masks(n, 60, 106, generator=gen(0), **kw).numpy()

    def test_the_shape_and_coverage_match_the_numpy_generator(self):
        m = self.masks()
        self.assertEqual(m.shape, (600, 60, 106))
        rng = np.random.default_rng(0)
        ref = np.stack([dm.dead_patch_mask(60, 106, rng) for _ in range(600)])
        self.assertAlmostEqual(float(m.mean()), float(ref.mean()), delta=0.025)
        cover = m.mean(axis=(1, 2))
        self.assertGreater(float(cover.min()), 0.015)
        self.assertLess(float(cover.max()), 0.42)

    def test_they_lie_mostly_at_the_border_like_the_numpy_generator(self):
        m = self.masks()
        ring = np.zeros((60, 106), bool)
        ring[:6] = ring[-6:] = True
        ring[:, :11] = ring[:, -11:] = True
        centre = np.zeros((60, 106), bool)
        centre[15:45, 26:80] = True
        self.assertGreater(float(m[:, ring].mean()), 1.3 * float(m[:, centre].mean()))

    def test_the_coverage_band_is_followed(self):
        self.assertLess(float(self.masks(coverage=(0.02, 0.05)).mean()), 0.08)
        self.assertGreater(float(self.masks(coverage=(0.25, 0.35)).mean()), 0.15)

    def test_same_seed_same_masks_and_bad_settings_are_refused(self):
        np.testing.assert_array_equal(self.masks(n=5), self.masks(n=5))
        for kw in ({"coverage": (0.3, 0.1)}, {"coverage": (0.1, 1.5)}, {"n_patches": (0, 2)}, {"n_patches": (3, 1)}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                dt.dead_patch_masks(2, 60, 106, generator=gen(), **kw)

    def test_zero_images_is_an_empty_batch(self):
        self.assertEqual(tuple(dt.dead_patch_masks(0, 60, 106, generator=gen()).shape), (0, 60, 106))


@unittest.skipIf(torch is None, "needs torch")
class StreamTests(unittest.TestCase):
    """Frame rate and latency: the real camera delivers old frames, slower than the policy asks."""

    DT = 0.02

    def stream(self, n=2, fps=50.0, latency=(0.0, 0.0), phase=False):
        return dt.DepthStream(n, 4, 5, dt=self.DT, fps=fps, latency_ms=latency, random_phase=phase, generator=gen())

    def frames(self, count, n=2):
        """frame k is filled with k+1 so a delivered image names the step it was sensed at."""
        return [torch.full((n, 4, 5), float(k + 1)) for k in range(count)]

    def deliver(self, s, count, n=2):
        return [float(s.step(f)[0, 0, 0]) for f in self.frames(count, n)]

    def test_no_delay_at_the_control_rate_passes_every_frame_through(self):
        self.assertEqual(self.deliver(self.stream(), 6), [1, 2, 3, 4, 5, 6])

    def test_60hz_sensor_still_gives_one_new_frame_per_50hz_step(self):
        self.assertEqual(self.deliver(self.stream(fps=60.0), 6), [1, 2, 3, 4, 5, 6])

    def test_a_25hz_sensor_repeats_each_frame_for_two_steps(self):
        self.assertEqual(self.deliver(self.stream(fps=25.0), 8), [1, 1, 3, 3, 5, 5, 7, 7])

    def test_a_fixed_latency_delays_by_that_many_steps(self):
        out = self.deliver(self.stream(latency=(60.0, 60.0)), 8)
        self.assertEqual(out[3:], [1, 2, 3, 4, 5])  # 60 ms = 3 steps
        self.assertEqual(out[:3], [1, 1, 1])  # before the first delayed frame there is only the first one

    def test_latency_and_a_slow_sensor_add_up(self):
        out = self.deliver(self.stream(fps=25.0, latency=(40.0, 40.0)), 10)
        self.assertEqual(out, [1, 1, 1, 1, 3, 3, 5, 5, 7, 7])

    def test_latency_is_drawn_per_env_within_the_range(self):
        s = dt.DepthStream(500, 2, 2, dt=self.DT, fps=50.0, latency_ms=(40.0, 140.0), random_phase=False, generator=gen())
        steps = s.latency_steps.cpu().numpy()
        self.assertGreaterEqual(int(steps.min()), 2)
        self.assertLessEqual(int(steps.max()), 7)
        self.assertGreater(len(set(steps.tolist())), 3)  # really spread over the range, not one value

    def test_reset_reseeds_only_the_reset_envs(self):
        s = self.stream(n=2, latency=(60.0, 60.0))
        for f in self.frames(6, 2):
            s.step(f)
        s.reset(torch.tensor([1]))
        out = s.step(torch.full((2, 4, 5), 99.0))
        self.assertEqual(float(out[1, 0, 0]), 99.0)  # env 1: a new episode starts from its current frame
        self.assertEqual(float(out[0, 0, 0]), 4.0)  # env 0: still 3 steps behind (sensed at step 4)

    def test_reset_all_clears_every_env(self):
        s = self.stream(latency=(60.0, 60.0))
        for f in self.frames(6):
            s.step(f)
        s.reset(None)
        out = s.step(torch.full((2, 4, 5), 7.0))
        self.assertTrue(bool((out == 7.0).all()))

    def test_random_phase_changes_when_frames_arrive_not_how_often(self):
        s = dt.DepthStream(200, 1, 1, dt=self.DT, fps=25.0, latency_ms=(0.0, 0.0), random_phase=True, generator=gen())
        changes = torch.zeros(200)
        prev = s.step(torch.full((200, 1, 1), 1.0))
        for k in range(2, 42):
            cur = s.step(torch.full((200, 1, 1), float(k)))
            changes += (cur != prev).flatten().float()
            prev = cur
        self.assertTrue(bool(((changes >= 19) & (changes <= 21)).all()))  # 40 steps at 25 Hz is 20 new frames
        self.assertGreater(len(set(changes.tolist())), 0)


if __name__ == "__main__":
    unittest.main()
