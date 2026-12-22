# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Frozen DeFM EfficientNet-B0: a depth foundation model used as the depth encoder of Train C.

DeFM (ETH Zurich RSL, Apache-2.0, arXiv 2601.18923, https://github.com/leggedrobotics/defm) is an image backbone pre-trained on
60M depth images. This file re-implements the one variant we use, ``defm_efficientnet_b0`` (3.0M parameters), on top of
torchvision, so the training container needs no ``pip install defm``. The network and the preprocessing are ports of DeFM's
``defm/models/efficientnet_bifpn.py``, ``defm/models/bifpn.py`` and ``defm/utils/utils.py`` at commit
``4849a368d669ae5d34bcd612fa3620f0e8a7ab83`` (copyright ETH Zurich, Manthan Patel; licence text in ``DEFM_LICENSE``); the 3-channel
normalisation is batched and runs on the GPU here. ``tests/test_defm_encoder.py`` checks the output against DeFM's own code.

    depth (metres, flat, 0 = no reading) --3-channel log encoding--> resize 60x106 -> 128x224 --EfficientNet-B0 + BiFPN-->
    global feature (192, LayerNorm'ed)

The weights (12 MB, ``defm_efficientnet_b0.pth``) are fetched once by ``resources/fetch_defm.sh`` into the git-ignored
``.pretrained_checkpoints/defm/``. The encoder is frozen: no gradient, always in eval mode (its norms are GroupNorm, so eval mode
only matters for dropout/stochastic depth, which are off), and it runs under ``torch.no_grad`` in chunks.

The 3 channels (``preprocess_depth``): C1 = log1p(d) / log1p(100 m), C2 = log1p(d) / log1p(9 m) clipped to 1 (9, not 10: DeFM's
documented pretraining quirk), C3 = per-image min-max of log1p(d). Then resize and normalise with DeFM's mean / std. A pixel with no
reading is 0 m, as in DeFM's own pipeline.
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0
from torchvision.models.feature_extraction import create_feature_extractor

DEFM_MEAN = (0.248880, 0.495620, 0.492858)
DEFM_STD = (0.139357, 0.271314, 0.297177)
FEATURE_DIM = 192  # the pooled EfficientNet-B0 stage 6 (``c5``), after DeFM's LayerNorm
OUT_CHANNELS = 64  # BiFPN width of defm_efficientnet_b0 (config.json of the Hugging Face repo)
DEFAULT_SIZE = (128, 224)  # a multiple of 32 in both directions (the network's stride), close to the 60x106 aspect ratio
WEIGHTS_FILE = "defm_efficientnet_b0.pth"
_FETCH_HINT = "run `bash src/env/quadruped_go2_locomotion/resources/fetch_defm.sh` once (or set DEFM_WEIGHTS to the .pth)"


def default_weights_path() -> str:
    """``$DEFM_WEIGHTS`` or ``<repo>/.pretrained_checkpoints/defm/defm_efficientnet_b0.pth``."""
    env = os.environ.get("DEFM_WEIGHTS")
    if env:
        return env
    repo = Path(__file__).resolve().parents[4]
    return str(repo / ".pretrained_checkpoints" / "defm" / WEIGHTS_FILE)


# ---------------------------------------------------------------------------------------------------- the network


class _WeightedFusion(nn.Module):
    """Learnable weighted sum of two feature maps (BiFPN fusion)."""

    def __init__(self, n_inputs: int):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(n_inputs, dtype=torch.float32))

    def forward(self, features):
        w = F.relu(self.weights)
        w = w / (w.sum() + 1e-6)
        return sum(w[i] * f for i, f in enumerate(features))


class _BiFPNLayer(nn.Module):
    def __init__(self, out_channels: int, n_levels: int):
        super().__init__()
        self.n_levels = n_levels
        self.fuse_topdown = nn.ModuleList([_WeightedFusion(2) for _ in range(n_levels - 1)])
        self.fuse_bottomup = nn.ModuleList([_WeightedFusion(2) for _ in range(n_levels - 1)])
        self.convs = nn.ModuleList([nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in range(n_levels)])

    def forward(self, feats):
        td = [None] * self.n_levels
        td[-1] = feats[-1]
        for i in range(self.n_levels - 2, -1, -1):
            up = F.interpolate(td[i + 1], size=feats[i].shape[-2:], mode="nearest")
            td[i] = self.fuse_topdown[i]([feats[i], up])
        out = [None] * self.n_levels
        out[0] = td[0]
        for i in range(1, self.n_levels):
            down = F.max_pool2d(out[i - 1], kernel_size=2, stride=2)
            out[i] = self.fuse_bottomup[i - 1]([td[i], down])
        return [conv(f) for conv, f in zip(self.convs, out)]


class _BiFPN(nn.Module):
    def __init__(self, in_channels_list, out_channels: int, n_blocks: int = 1):
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(c, out_channels, 1) for c in in_channels_list])
        self.blocks = nn.ModuleList([_BiFPNLayer(out_channels, len(in_channels_list)) for _ in range(n_blocks)])

    def forward(self, inputs: OrderedDict):
        feats = [proj(inputs[k]) for proj, k in zip(self.proj, inputs.keys())]
        for block in self.blocks:
            feats = block(feats)
        return OrderedDict(zip(inputs.keys(), feats))


def _replace_bn_with_gn(model: nn.Module, groups: int = 32) -> nn.Module:
    """DeFM trains its CNNs with GroupNorm instead of BatchNorm; the group count falls back to a divisor of the channels."""
    for name, module in model.named_children():
        if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            channels = module.num_features
            n = groups
            while n > 1 and channels % n != 0:
                n //= 2
            setattr(model, name, nn.GroupNorm(num_groups=n if channels % n == 0 else 1, num_channels=channels))
        else:
            _replace_bn_with_gn(module, groups)
    return model


class EfficientNetBiFPN(nn.Module):
    """torchvision EfficientNet-B0 (no ImageNet weights, GroupNorm) + BiFPN, as in DeFM. Parameter names equal DeFM's."""

    def __init__(self, out_channels: int = OUT_CHANNELS, n_blocks: int = 1):
        super().__init__()
        backbone = _replace_bn_with_gn(efficientnet_b0(weights=None), 32)
        # stage outputs: /8 (40 ch), /16 (80 ch), /32 (192 ch)
        self.backbone = create_feature_extractor(backbone, return_nodes={"features.3": "c3", "features.4": "c4", "features.6": "c5"})
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fpn = _BiFPN([40, 80, FEATURE_DIM], out_channels, n_blocks=n_blocks)
        norm = partial(nn.LayerNorm, eps=1e-6)
        self.norm_cls = norm(FEATURE_DIM)
        self.norm_patch = norm(out_channels)

    def forward(self, x: torch.Tensor, norm: bool = True) -> dict:
        feats = OrderedDict(self.backbone(x).items())
        global_feat = self.global_pool(feats["c5"]).flatten(1)
        fpn = self.fpn(feats)
        if norm:
            global_feat = self.norm_cls(global_feat)
            for k in fpn:
                fpn[k] = self.norm_patch(fpn[k].permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return {"global_backbone": global_feat, "dense_bifpn": {"P3": fpn["c3"], "P4": fpn["c4"], "P5": fpn["c5"]}}


def load_weights(model: nn.Module, path: str) -> None:
    """Strict load of a DeFM ``.pth`` (``{"model": state_dict}``): a missing or unexpected key is an error, not a warning."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model", state), strict=True)


# ---------------------------------------------------------------------------------------------------- preprocessing


def preprocess_depth(depth_m: torch.Tensor, height: int, width: int, size: tuple[int, int] | None = DEFAULT_SIZE,
                     normalise: bool = True) -> torch.Tensor:
    """``(N, H*W)`` metres (flat, row-major, 0 = no reading) -> ``(N, 3, *size)`` in DeFM's 3-channel format.

    With ``normalise=False`` the channels are returned at the input resolution, before resize and mean / std (for tests).
    Every image is processed on its own: its C3 channel uses its own min and max.
    """
    if depth_m.shape[-1] != height * width:
        raise ValueError(f"depth has {depth_m.shape[-1]} pixels per env, expected {height}x{width}={height * width}")
    d = torch.nan_to_num(depth_m.reshape(-1, height, width).float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 100.0)
    log_d = torch.log1p(d)
    c1 = log_d / math.log1p(100.0)
    c2 = (log_d / math.log1p(9.0)).clamp(0.0, 1.0)
    lo = log_d.amin(dim=(-2, -1), keepdim=True)
    hi = log_d.amax(dim=(-2, -1), keepdim=True)
    span = hi - lo
    c3 = torch.where(span > 0, (log_d - lo) / span.clamp_min(1e-12), torch.zeros_like(log_d))  # a flat image has no relative range
    x = torch.stack((c1, c2, c3), dim=1)
    if not normalise:
        return x
    if size is not None and tuple(size) != (height, width):
        x = F.interpolate(x, size=tuple(size), mode="bilinear", align_corners=False, antialias=True)
    mean = x.new_tensor(DEFM_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(DEFM_STD).view(1, 3, 1, 1)
    return (x - mean) / std


# ---------------------------------------------------------------------------------------------------- the encoder

_DEFAULT = object()


class DefmDepthEncoder(nn.Module):
    """Flat depth in metres ``(..., H*W)`` -> DeFM global feature ``(..., 192)``. Frozen; no gradient; always in eval mode.

    ``weights_path``: default = :func:`default_weights_path`; ``None`` = random weights (shape checks only); a missing file raises.
    ``chunk``: images per forward pass, bounds the memory of the activations. ``half``: run the backbone in fp16 on CUDA.
    """

    def __init__(self, height: int = 60, width: int = 106, size: tuple[int, int] = DEFAULT_SIZE,
                 weights_path: str | None | object = _DEFAULT, chunk: int = 256, half: bool = False):
        super().__init__()
        self.height, self.width, self.size, self.chunk, self.half = height, width, tuple(size), int(chunk), half
        self.net = EfficientNetBiFPN()
        if weights_path is _DEFAULT:
            weights_path = default_weights_path()
        if weights_path is not None:
            if not os.path.isfile(weights_path):
                raise FileNotFoundError(f"DeFM weights not found at {weights_path}: {_FETCH_HINT}")
            load_weights(self.net, weights_path)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):  # frozen: a policy.train() must not flip it
        return super().train(False)

    @torch.no_grad()
    def forward(self, depth_m: torch.Tensor) -> torch.Tensor:
        lead = depth_m.shape[:-1]
        flat = depth_m.reshape(-1, depth_m.shape[-1])
        out = []
        for part in flat.split(self.chunk):
            x = preprocess_depth(part, self.height, self.width, self.size)
            if self.half and x.is_cuda:
                with torch.autocast("cuda", dtype=torch.float16):
                    feat = self.net(x)["global_backbone"]
            else:
                feat = self.net(x)["global_backbone"]
            out.append(feat.float())
        return torch.cat(out).reshape(*lead, FEATURE_DIM)
