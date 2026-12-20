"""
@brief Custom observation terms: the command slice for older policies and a downsampled depth image.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def commands_head(env: ManagerBasedRLEnv, command_name: str, width: int) -> torch.Tensor:
    """
    @brief The first ``width`` values of a command, for policies trained before height became the sixth command.

    @details Used by play / eval only (src/play/policy_interface.py); the command term itself is unchanged.

    @param env The environment.
    @param command_name Command term to read (base_velocity).
    @param width Number of leading command values to keep (5 for policies without the height command).
    @return Tensor of shape (num_envs, width).
    """
    return env.command_manager.get_command(command_name)[:, :width]


def depth_array(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg) -> torch.Tensor:
    """
    @brief Get the depth array from the robot's perspective.

    @details
    This function can be used to create a curriculum term based on the depth array, for example by computing the
    mean depth or the number of pixels with a depth smaller than a certain threshold.

    @param env The environment.
    @param asset_cfg The camera sensor to read.
    @return The depth array from the robot's perspective.
    """
    camera = env.scene[asset_cfg.name]

    depth = camera.data.output["distance_to_camera"]

    depth_sampled = depth[:, ::20, ::20]

    depth_flat = depth_sampled.flatten(start_dim=1)

    return depth_flat
