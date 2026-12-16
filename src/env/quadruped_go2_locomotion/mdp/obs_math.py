# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation maths kept free of Isaac Lab imports, so it can be unit-tested anywhere with torch.

``command_obs`` lets a training profile choose how many command columns the network sees. The command buffer is 6 wide
(lin_x, lin_y, ang_z, pitch, lean, height); the stacked policy observes all 6 (48 values per frame), the iter4 policy
observes the first 5 (47 per frame) and holds its height at a constant 0.337 m. Rewards read the buffer, not the
observation, so they are unaffected by the width the policy sees.
"""

from __future__ import annotations

import torch

COMMAND_DIMS = (5, 6)


def command_obs(command: torch.Tensor, command_dim: int) -> torch.Tensor:
    """The first ``command_dim`` columns of the command buffer, as a copy (the observation manager noises and clips
    in place, and must never touch the command buffer)."""
    if command_dim not in COMMAND_DIMS:
        raise ValueError(f"command_dim must be one of {COMMAND_DIMS}, got {command_dim}")
    if command.shape[1] < command_dim:
        raise ValueError(f"command_dim {command_dim} exceeds the command buffer width {command.shape[1]}")
    return command[:, :command_dim].clone()
