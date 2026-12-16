# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Foot-clearance reward maths, kept free of Isaac Lab imports so it can be unit-tested on any interpreter with torch.

``mdp/rewards.py`` reads the simulator state (foot heights, contact-point speeds, the command) and hands plain tensors
to these functions; the tests in ``src/env/tests/test_gait_rewards.py`` load this file by path, exactly like
``height_command.py``.

Why these exist (iter4_realistic dragged its feet): ``foot_lift_exp`` scores the foot sphere's centre height, and that
centre sits one foot radius (0.022 m) above the ground, so with ``min_height=0.03`` a foot skimming the floor already
scored ``exp(-0.008/0.1) = 0.92`` and the term logged 94% of its maximum: no gradient to lift. See
``docs/`` and ``src/training/profiles/iter5_gait_yaw.yaml``.
"""

from __future__ import annotations

import torch


def velocity_gate(command: torch.Tensor, eps: float = 1e-2) -> torch.Tensor:
    """True per env when any of lin_x / lin_y / ang_z is commanded non-zero (pitch, lean and height do not count).

    ``command`` is the (N, >=3) command buffer. This is the same condition as ``rewards._velocity_commanded``: a
    yaw-only command counts as locomoting, a pitch/lean-only or all-zero command does not.
    """
    return (command[:, :3].abs() > eps).any(dim=-1)


def foot_lift_kernel(foot_z: torch.Tensor, min_height: float, std: float) -> torch.Tensor:
    """Per-foot lift score in (0, 1]: 1 at or above ``min_height``, decaying with the shortfall below it.

    The exponent is clamped to <= 0 so the score saturates at 1 instead of growing past the threshold, and decays toward
    0 (never overflows) however far a foot is below it. ``foot_z`` is (N, n_feet); the result has the same shape.
    """
    return torch.exp(torch.clamp(foot_z - min_height, max=0.0) / std)


def swing_clearance_penalty(
    foot_z: torch.Tensor,
    foot_speed: torch.Tensor,
    target_height: float,
    rest_height: float,
    speed_scale: float,
) -> torch.Tensor:
    """Penalty in [0, 1] for feet that move fast while close to the ground (dragging / scuffing), mean over feet.

    Per foot: ``clamp((target - z) / (target - rest), 0, 1) * tanh(speed / speed_scale)``.
    - a planted foot (speed ~ 0) costs ~0, whatever its height;
    - a foot at or above ``target_height`` costs 0, however fast it moves;
    - a foot sliding along the ground (z ~ ``rest_height``, speed >> ``speed_scale``) costs ~1.
    ``foot_z`` is the foot-sphere CENTRE height (so ``rest_height`` is the foot radius, 0.022 m for the Go2) and
    ``foot_speed`` the horizontal contact-point speed (m/s); both are (N, n_feet). Returns (N,).
    """
    if target_height <= rest_height:
        raise ValueError(f"target_height ({target_height}) must exceed rest_height ({rest_height})")
    shortfall = torch.clamp((target_height - foot_z) / (target_height - rest_height), 0.0, 1.0)
    return (shortfall * torch.tanh(foot_speed / speed_scale)).mean(dim=1)
