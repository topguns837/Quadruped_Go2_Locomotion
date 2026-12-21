# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Actor-critic whose actor sees a depth image (Train C, docs/perceptive_locomotion_plan.md step 8).

    actor : depth --CNN--> latent  (+)  stacked proprioception --GRU--> MLP --> action
    critic: [critic, terrain] --GRU--> MLP --> value        (exactly Train B's critic; privileged, dropped at deploy)

RSL-RL's own actor-critics only take flat 1D observations and build plain MLPs, so the image needs this subclass of
``ActorCriticRecurrent``. Everything else (acting, evaluating, hidden states, the update's masked batch mode, the action
distribution) is inherited unchanged. The depth group reaches us flattened (``H*W`` values per env, metres, 0 = no reading);
:class:`DepthEncoder` turns it back into an image, so it works on ``(N, H*W)`` while stepping and ``(T, N, H*W)`` in the update.

Normalisation: depth is scaled by the sensor range inside the encoder, and only the proprioception goes through an
``EmpiricalNormalization`` (``proprio_normalizer``); mixing raw pixels into those statistics would be meaningless.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.modules import ActorCriticRecurrent
from rsl_rl.networks import EmpiricalNormalization
from tensordict import TensorDict


class DepthEncoder(nn.Module):
    """Small CNN: a flattened depth image in metres -> a latent vector.

    Two input channels: the depth scaled by the sensor's far range and clipped to [0, 1], and a 0/1 mask of pixels that
    have a reading (the camera reports holes as exactly 0, which would otherwise look like an obstacle at zero range).
    """

    def __init__(self, height: int, width: int, latent: int = 32, channels: tuple[int, ...] = (16, 32, 32),
                 near: float = 0.28, far: float = 2.0) -> None:
        super().__init__()
        self.height, self.width, self.latent, self.near, self.far = height, width, latent, near, far
        layers: list[nn.Module] = []
        c_in = 2
        for i, c_out in enumerate(channels):
            layers += [nn.Conv2d(c_in, c_out, kernel_size=5 if i == 0 else 3, stride=2, padding=2 if i == 0 else 1), nn.ELU()]
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, 2, height, width)).numel()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(flat, latent), nn.ELU())

    def preprocess(self, depth_m: torch.Tensor) -> torch.Tensor:
        """``(..., P)`` metres -> ``(..., 2, P)``: scaled depth and the has-a-reading mask."""
        valid = (depth_m > 0.0).to(depth_m.dtype)
        scaled = torch.clamp(depth_m / self.far, 0.0, 1.0)
        return torch.stack((scaled, valid), dim=-2)

    def forward(self, depth_m: torch.Tensor) -> torch.Tensor:
        if depth_m.shape[-1] != self.height * self.width:
            raise ValueError(f"depth has {depth_m.shape[-1]} pixels per env, the encoder expects {self.height}x{self.width}")
        lead = depth_m.shape[:-1]
        x = self.preprocess(depth_m.reshape(-1, self.height * self.width)).reshape(-1, 2, self.height, self.width)
        return self.head(self.conv(x)).reshape(*lead, self.latent)


class ActorCriticDepthRecurrent(ActorCriticRecurrent):
    """``ActorCriticRecurrent`` whose actor input is ``[proprio groups, DepthEncoder(depth group)]``.

    ``obs_groups["policy"]`` lists the proprio groups and ``depth_group``; the others (``critic``) are untouched.
    """

    def __init__(self, obs: TensorDict, obs_groups: dict[str, list[str]], num_actions: int,
                 actor_obs_normalization: bool = False, critic_obs_normalization: bool = False,
                 depth_group: str = "depth", depth_h: int = 60, depth_w: int = 106, depth_latent: int = 32,
                 depth_channels: tuple[int, ...] | list[int] = (16, 32, 32), depth_near: float = 0.28,
                 depth_far: float = 2.0, **kwargs) -> None:
        if depth_group not in obs_groups["policy"]:
            raise ValueError(f"obs_groups['policy'] must list the depth group {depth_group!r}: {obs_groups['policy']}")
        self.depth_group = depth_group
        self.proprio_groups = [g for g in obs_groups["policy"] if g != depth_group]
        # The base class sizes the actor GRU/MLP from the widths it sees. Show it the latent in place of the pixels.
        stand_in = {g: obs[g] for g in obs.keys() if g != depth_group}
        stand_in[depth_group] = torch.zeros(obs[depth_group].shape[0], depth_latent, device=obs[depth_group].device)
        super().__init__(TensorDict(stand_in, batch_size=obs.batch_size), obs_groups, num_actions,
                         actor_obs_normalization=False, critic_obs_normalization=critic_obs_normalization, **kwargs)
        if obs[depth_group].shape[-1] != depth_h * depth_w:
            raise ValueError(
                f"the {depth_group!r} group has {obs[depth_group].shape[-1]} values per env, but depth_h x depth_w is "
                f"{depth_h}x{depth_w}={depth_h * depth_w} (set agent.policy.depth_h/depth_w to env.depth.image)"
            )
        self.depth_encoder = DepthEncoder(depth_h, depth_w, depth_latent, tuple(depth_channels), depth_near, depth_far)
        n_proprio = sum(obs[g].shape[-1] for g in self.proprio_groups)
        self.proprio_normalization = actor_obs_normalization
        self.proprio_normalizer = EmpiricalNormalization(n_proprio) if actor_obs_normalization else nn.Identity()
        print(f"Depth encoder: {self.depth_encoder}")

    def _proprio(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[g] for g in self.proprio_groups], dim=-1)

    def get_actor_obs(self, obs: TensorDict) -> torch.Tensor:
        proprio = self.proprio_normalizer(self._proprio(obs))
        return torch.cat((proprio, self.depth_encoder(obs[self.depth_group])), dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        if self.proprio_normalization:
            self.proprio_normalizer.update(self._proprio(obs))
        super().update_normalization(obs)  # the critic's (the base's actor flag is off)


def register_with_runner() -> None:
    """Make ``class_name: ActorCriticDepthRecurrent`` resolvable. RSL-RL's runner builds the policy with
    ``eval(class_name)`` in its own module, which only knows its own classes; no RSL-RL file is edited. Idempotent."""
    import rsl_rl.runners.on_policy_runner as runner_module

    runner_module.ActorCriticDepthRecurrent = ActorCriticDepthRecurrent
