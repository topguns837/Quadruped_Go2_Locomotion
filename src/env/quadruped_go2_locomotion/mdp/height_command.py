# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
@brief Pure-torch maths for the base-height command (no Isaac Sim imports, so it is unit-testable anywhere).

@details Height is the sixth command component, ``cmd[:, 5]`` (metres, world-z of the base). It is a *command and reward
only*: the policy observes the COMMANDED height (known on the robot, like the velocity command) and is rewarded
against the simulator's ground-truth ``root_pos_w[:, 2]``. Actual height is never an observation, because the
real robot cannot measure it -- so this is open-loop on hardware and the policy must infer the achieved height
from proprioception.

Unlike lin_x/lin_y/ang_z/pitch/lean, height is NOT zeroed for standing envs: a standing robot still has a stance
height to hold. The hard stand-still gate (rewards._any_commanded) reads only columns 0-4, so a non-zero height
never turns that gate off.
"""

from __future__ import annotations

import torch

HEIGHT_COLUMN = 5


def pad_command(values: list[float], nominal_height: float) -> list[float]:
    """
    @brief A 6-value command from 5 or 6 values: a 5-value command (no height) gets the nominal stance height appended.

    @details Every path that builds the manual command goes through this, including its initial value, so it is always as
    wide as the command buffer (it was initialised 5 wide, and the first step of play.py --manual_commands, which runs
    before the slider has written anything, failed assigning it into the 6-wide buffer).

    @param values The command, 5 or 6 values.
    @param nominal_height Height appended to a 5-value command (m).
    @return A list of 6 values.
    @throws ValueError values does not have 5 or 6 entries.
    """
    if len(values) == 5:
        return [*values, float(nominal_height)]
    if len(values) == 6:
        return list(values)
    raise ValueError(f"command needs 5 or 6 values, got {len(values)}")


def sample_target_height(
    num: int, height_range: tuple[float, float] | None, nominal: float, device: str | torch.device
) -> torch.Tensor:
    """
    @brief (num,) target heights ~ U(low, high), or all ``nominal`` when no range is configured.

    @param num Number of heights to draw.
    @param height_range (low, high) in metres, or None for a fixed height.
    @param nominal Height used when no range is configured (m).
    @param device Torch device for the result.
    @return Tensor of shape (num,) in metres.
    @throws ValueError low is greater than high.
    """
    if height_range is None:
        return torch.full((num,), float(nominal), device=device)
    low, high = height_range
    if low > high:
        raise ValueError(f"height range must be (low, high) with low <= high, got {height_range}")
    return torch.empty(num, device=device).uniform_(low, high)


def adaptive_height_target(
    cmd: torch.Tensor,
    pitch_sensitivity: float,
    lean_sensitivity: float,
    fallback_height: float | None = None,
) -> torch.Tensor:
    """
    @brief Per-env height the reward should score against: commanded height plus the pitch/lean allowance.

    @details
    ``cmd`` is the command buffer, (N, 6) with height in column 5. A legacy 5-wide buffer (no height command)
    uses ``fallback_height`` instead and raises if none is given, so a missing height command can never silently
    become a target of 0 m.

    @param cmd Command buffer, (N, 6) with height in column 5, or a legacy (N, 5).
    @param pitch_sensitivity Metres added per radian of commanded pitch.
    @param lean_sensitivity Metres added per radian of commanded lean.
    @param fallback_height Fixed target for a 5-wide command; required in that case.
    @return Target height per env, shape (N,).
    @throws ValueError The command has no height column and no fallback_height was given.
    """
    if cmd.shape[1] > HEIGHT_COLUMN:
        base = cmd[:, HEIGHT_COLUMN]
    elif fallback_height is not None:
        base = torch.full_like(cmd[:, 0], float(fallback_height))
    else:
        raise ValueError(
            f"command has {cmd.shape[1]} columns, so there is no height command (column {HEIGHT_COLUMN}); "
            "pass fallback_height to use a fixed target"
        )
    return base + pitch_sensitivity * torch.abs(cmd[:, 3]) + lean_sensitivity * torch.abs(cmd[:, 4])
