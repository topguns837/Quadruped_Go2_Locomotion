# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The frozen DeFM EfficientNet-B0 depth encoder (modules/defm_encoder.py): torch + torchvision only, no simulator, no `defm` package.

Run in the container: ``python.sh -m pytest src/env/tests/test_defm_encoder.py``.

Tests that need the downloaded weights skip (with the fix in the reason) until ``fetch_defm.sh`` has been run. The test against
DeFM's own code runs only when its source is available (``DEFM_REFERENCE_SRC=/path/to/defm_repo``, a plain ``git clone``).
"""

import importlib.util
import os
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
torchvision = pytest.importorskip("torchvision")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PATH = os.path.join(HERE, "..", "quadruped_go2_locomotion", "modules", "defm_encoder.py")
spec = importlib.util.spec_from_file_location("defm_encoder", PATH)
defm = importlib.util.module_from_spec(spec)
sys.modules["defm_encoder"] = defm
spec.loader.exec_module(defm)

WEIGHTS = defm.default_weights_path()
needs_weights = pytest.mark.skipif(not os.path.isfile(WEIGHTS), reason=f"run fetch_defm.sh first ({WEIGHTS} is missing)")
H, W = 60, 106  # the policy's depth image


def depth_batch(n=3, seed=0, holes=True):
    """Metres, row-major flat, 0 = no reading, like DepthImageFlat."""
    g = np.random.default_rng(seed)
    d = g.uniform(0.3, 2.0, size=(n, H * W)).astype(np.float32)
    if holes:
        d[g.random(d.shape) < 0.1] = 0.0
    return torch.from_numpy(d)


def reference_3channel(depth_hw: np.ndarray) -> np.ndarray:
    """DeFM's metric-aware normalisation, written out from its published algorithm (one image, numpy, (H, W, 3))."""
    d = np.nan_to_num(depth_hw, nan=0.0, posinf=0.0, neginf=0.0)
    d = np.clip(d, 0, 100.0)
    log_d = np.log1p(d)
    c1 = log_d / np.log1p(100.0)
    c2 = np.clip(log_d / np.log1p(9.0), 0, 1)  # 9.0, not 10.0: DeFM's documented pretraining quirk
    lo, hi = np.log1p(d.min()), np.log1p(d.max())
    c3 = (log_d - lo) / (hi - lo) if hi > lo else np.zeros_like(log_d)
    return np.stack([c1, c2, c3], axis=-1)


class TestPreprocess:
    def test_the_three_channels_match_the_published_algorithm(self):
        batch = depth_batch(4)
        out = defm.preprocess_depth(batch, H, W, size=(H, W), normalise=False)  # (N, 3, H, W), before resize / mean-std
        assert out.shape == (4, 3, H, W)
        for i in range(4):
            expected = reference_3channel(batch[i].numpy().reshape(H, W)).transpose(2, 0, 1)
            np.testing.assert_allclose(out[i].numpy(), expected, atol=1e-5)

    def test_resize_and_normalisation_match_torchvision(self):
        import torchvision.transforms.v2 as tt

        batch = depth_batch(2)
        out = defm.preprocess_depth(batch, H, W, size=(128, 224))
        assert out.shape == (2, 3, 128, 224)
        norm = tt.Compose([tt.Resize((128, 224)), tt.Normalize(mean=defm.DEFM_MEAN, std=defm.DEFM_STD)])
        for i in range(2):
            stack = torch.from_numpy(reference_3channel(batch[i].numpy().reshape(H, W)).transpose(2, 0, 1).copy()).float()
            np.testing.assert_allclose(out[i].numpy(), norm(stack).numpy(), atol=2e-5)

    def test_nan_inf_and_all_holes_stay_finite(self):
        d = depth_batch(3)
        d[0, :5] = float("nan")
        d[1, :5] = float("inf")
        d[2] = 0.0  # an image with no reading at all: DeFM's per-image min-max would divide by zero
        assert torch.isfinite(defm.preprocess_depth(d, H, W)).all()

    def test_one_image_does_not_depend_on_its_neighbours_in_the_batch(self):
        batch = depth_batch(4)
        together = defm.preprocess_depth(batch, H, W)
        alone = defm.preprocess_depth(batch[2:3], H, W)
        torch.testing.assert_close(together[2:3], alone)

    def test_a_wrong_pixel_count_is_refused_clearly(self):
        with pytest.raises(ValueError, match="6360"):
            defm.preprocess_depth(torch.zeros(2, 100), H, W)


class TestNetwork:
    def test_architecture_has_the_published_size_and_head_shapes(self):
        net = defm.EfficientNetBiFPN(out_channels=64)
        assert abs(sum(p.numel() for p in net.parameters()) / 1e6 - 3.01) < 0.01
        net.eval()
        with torch.no_grad():
            out = net(torch.randn(2, 3, 128, 224))
        assert out["global_backbone"].shape == (2, defm.FEATURE_DIM) and defm.FEATURE_DIM == 192
        assert {k: tuple(v.shape[1:]) for k, v in out["dense_bifpn"].items()} == {"P3": (64, 16, 28), "P4": (64, 8, 14), "P5": (64, 4, 7)}

    @needs_weights
    def test_the_downloaded_weights_load_strictly(self):
        net = defm.EfficientNetBiFPN(out_channels=64)
        defm.load_weights(net, WEIGHTS)  # strict: raises on any missing or unexpected key

    @needs_weights
    def test_features_equal_defms_own_code(self):
        src = os.environ.get("DEFM_REFERENCE_SRC")
        if not src or not os.path.isdir(os.path.join(src, "defm")):
            pytest.skip("set DEFM_REFERENCE_SRC to a clone of github.com/leggedrobotics/defm to compare with the reference code")
        pkg = types.ModuleType("defm")
        pkg.__path__ = [os.path.join(src, "defm")]
        models = types.ModuleType("defm.models")
        models.__path__ = [os.path.join(src, "defm", "models")]
        saved = {k: sys.modules.get(k) for k in ("defm", "defm.models")}
        sys.modules["defm"], sys.modules["defm.models"] = pkg, models
        try:
            from defm.models.efficientnet_bifpn import EfficientNetBiFPN as Reference
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        ref = Reference("efficientnet_b0", out_channels=64, pretrained=False).eval()
        ref.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model"])
        ours = defm.EfficientNetBiFPN(out_channels=64).eval()
        defm.load_weights(ours, WEIGHTS)
        x = torch.randn(2, 3, 128, 224)
        with torch.no_grad():
            a, b = ref(x), ours(x)
        torch.testing.assert_close(b["global_backbone"], a["global_backbone"], atol=1e-5, rtol=1e-5)
        for k in ("P3", "P4", "P5"):
            torch.testing.assert_close(b["dense_bifpn"][k], a["dense_bifpn"][k], atol=1e-5, rtol=1e-5)


class TestEncoder:
    @needs_weights
    def test_a_depth_batch_becomes_one_192_vector_per_env(self):
        enc = defm.DefmDepthEncoder(H, W)
        out = enc(depth_batch(5))
        assert out.shape == (5, 192) and torch.isfinite(out).all()

    @needs_weights
    def test_leading_dimensions_are_kept(self):
        enc = defm.DefmDepthEncoder(H, W)
        flat = depth_batch(6)
        out = enc(flat.reshape(2, 3, H * W))
        assert out.shape == (2, 3, 192)
        torch.testing.assert_close(out.reshape(6, 192), enc(flat), atol=1e-5, rtol=1e-5)

    @needs_weights
    def test_it_is_frozen_and_stays_in_eval_mode(self):
        enc = defm.DefmDepthEncoder(H, W)
        enc.train()
        assert not enc.training and all(not m.training for m in enc.modules())
        assert all(not p.requires_grad for p in enc.parameters())
        out = enc(depth_batch(2))
        assert not out.requires_grad

    @needs_weights
    def test_chunking_does_not_change_the_result(self):
        flat = depth_batch(7)
        a = defm.DefmDepthEncoder(H, W, chunk=3)(flat)
        b = defm.DefmDepthEncoder(H, W, chunk=64)(flat)
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    @needs_weights
    def test_the_features_react_to_the_scene(self):
        enc = defm.DefmDepthEncoder(H, W)
        near = torch.full((1, H * W), 0.5)
        far = torch.full((1, H * W), 1.9)
        ramp = torch.linspace(0.4, 1.9, H).repeat_interleave(W).unsqueeze(0)
        f = torch.cat([enc(near), enc(far), enc(ramp)])
        assert (f[0] - f[1]).abs().max() > 1e-3 and (f[0] - f[2]).abs().max() > 1e-3

    def test_a_missing_weights_file_says_how_to_fetch_it(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="fetch_defm.sh"):
            defm.DefmDepthEncoder(H, W, weights_path=str(tmp_path / "nope.pth"))

    def test_random_init_works_without_weights_for_shape_checks(self):
        enc = defm.DefmDepthEncoder(H, W, weights_path=None)
        assert enc(depth_batch(2)).shape == (2, 192)
