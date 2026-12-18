from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def commands_head(env: ManagerBasedRLEnv, command_name: str, width: int) -> torch.Tensor:
    """The first ``width`` values of a command, for policies trained before height became the sixth command.

    Used by play / eval only (src/play/policy_interface.py); the command term itself is unchanged.
    """
    return env.command_manager.get_command(command_name)[:, :width]
