# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
@brief Foot-clearance reward maths, kept free of Isaac Lab imports so it can be unit-tested on any interpreter with torch.

@details ``mdp/rewards.py`` reads the simulator state (foot heights, contact-point speeds, the command) and hands plain
tensors to these functions; the tests in ``src/env/tests/test_gait_rewards.py`` load this file by path, exactly like
``height_command.py``.

Why these exist (iter4_realistic dragged its feet): ``foot_lift_exp`` scores the foot sphere's centre height, and that
centre sits one foot radius (0.022 m) above the ground, so with ``min_height=0.03`` a foot skimming the floor already
scored ``exp(-0.008/0.1) = 0.92`` and the term logged 94% of its maximum: no gradient to lift. See ``docs/`` and
``src/training/profiles/iter5_gait_yaw.yaml``.
"""

from __future__ import annotations

import torch


def velocity_gate(command: torch.Tensor, eps: float = 1e-2) -> torch.Tensor:
    """
    @brief True per env when any of lin_x / lin_y / ang_z is commanded non-zero (pitch, lean and height do not count).

    @details This is the same condition as ``rewards._velocity_commanded``: a yaw-only command counts as locomoting, a
    pitch/lean-only or all-zero command does not.

    @param command The (N, >=3) command buffer.
    @param eps Magnitude above which a command component counts as non-zero.
    @return Boolean tensor of shape (N,).
    """
    return (command[:, :3].abs() > eps).any(dim=-1)


def foot_lift_kernel(foot_z: torch.Tensor, min_height: float, std: float) -> torch.Tensor:
    """
    @brief Per-foot lift score in (0, 1]: 1 at or above ``min_height``, decaying with the shortfall below it.

    @details The exponent is clamped to <= 0 so the score saturates at 1 instead of growing past the threshold, and decays
    toward 0 (never overflows) however far a foot is below it.

    @param foot_z Foot-sphere centre heights, shape (N, n_feet).
    @param min_height Height at or above which a foot scores 1.
    @param std Decay length of the kernel (m).
    @return Scores with the same shape as foot_z.
    """
    return torch.exp(torch.clamp(foot_z - min_height, max=0.0) / std)


def swing_clearance_penalty(
    foot_z: torch.Tensor,
    foot_speed: torch.Tensor,
    target_height: float,
    rest_height: float,
    speed_scale: float,
) -> torch.Tensor:
    """
    @brief Penalty in [0, 1] for feet that move fast while close to the ground (dragging / scuffing), mean over feet.

    @details Per foot: ``clamp((target - z) / (target - rest), 0, 1) * tanh(speed / speed_scale)``.
    - a planted foot (speed ~ 0) costs ~0, whatever its height;
    - a foot at or above ``target_height`` costs 0, however fast it moves;
    - a foot sliding along the ground (z ~ ``rest_height``, speed >> ``speed_scale``) costs ~1.

    @param foot_z Foot-sphere CENTRE heights, shape (N, n_feet).
    @param foot_speed Horizontal contact-point speeds (m/s), shape (N, n_feet).
    @param target_height Height at or above which a foot costs nothing (m).
    @param rest_height Foot-sphere centre height on the ground, i.e. the foot radius (0.022 m for the Go2).
    @param speed_scale Speed at which tanh reaches about 0.76 (m/s).
    @return Penalty per env, shape (N,).
    @throws ValueError target_height is not above rest_height.
    """
    if target_height <= rest_height:
        raise ValueError(f"target_height ({target_height}) must exceed rest_height ({rest_height})")
    shortfall = torch.clamp((target_height - foot_z) / (target_height - rest_height), 0.0, 1.0)
    return (shortfall * torch.tanh(foot_speed / speed_scale)).mean(dim=1)
