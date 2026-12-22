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
from rsl_rl.networks import MLP, EmpiricalNormalization, Memory
from rsl_rl.utils import unpad_trajectories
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


class ActorCriticPerceptive(ActorCriticRecurrent):
    """Train C with iter4's networks: the MLP sees the proprioception directly, only the PICTURE goes through a GRU.

        actor : proprio (47) -----------------------------------------------------+
                depth -> encoder -> Linear -> GRU -> h  ---------------------------+--> [proprio | h] -> MLP -> action
        critic: [critic, terrain] -> MLP -> value      (a plain MLP, as in iter4 / A / B: privileged, no memory)

    This is what makes an exact warm start from a blind MLP possible: the MLP's first layer is the parent's (47 columns) plus new
    columns for ``h`` that start at zero (``agents/warm_start.py``). ``obs_groups["policy"]`` lists the proprio groups and ``depth_group``.

    ``encoder``: ``small_cnn`` (the 3-conv :class:`DepthEncoder`, trained, reads the flat pixels) or ``features`` (the depth group already
    holds a feature vector, e.g. from the frozen DeFM encoder computed inside the observation term; nothing to train before the GRU).
    Observation normalisation is not supported: iter4 and A/B train on raw inputs.

    RSL-RL stores a hidden state for the critic too, so ``get_hidden_states`` returns a small dummy tensor for it, and ``evaluate`` unpads
    the padded trajectory batch itself (the GRU's own unpadding does not run for the critic).
    """

    def __init__(self, obs: TensorDict, obs_groups: dict[str, list[str]], num_actions: int, actor_obs_normalization: bool = False,
                 critic_obs_normalization: bool = False, actor_hidden_dims: tuple[int, ...] | list[int] = (256, 512, 128),
                 critic_hidden_dims: tuple[int, ...] | list[int] = (256, 512, 128), activation: str = "elu",
                 init_noise_std: float = 1.0, noise_std_type: str = "scalar", rnn_type: str = "gru", rnn_hidden_dim: int = 64,
                 rnn_num_layers: int = 1, depth_group: str = "depth", depth_h: int = 60, depth_w: int = 106, depth_latent: int = 64,
                 depth_channels: tuple[int, ...] | list[int] = (16, 32, 32), depth_near: float = 0.28, depth_far: float = 2.0,
                 visual_proj_dim: int = 128, encoder: str = "small_cnn", **kwargs) -> None:
        if actor_obs_normalization or critic_obs_normalization:
            raise ValueError("ActorCriticPerceptive does not support observation normalisation (iter4 and A/B train on raw inputs)")
        if kwargs:
            print("ActorCriticPerceptive.__init__ got unexpected arguments, which will be ignored: " + str(list(kwargs)))
        if encoder not in ("small_cnn", "features"):
            raise ValueError(f"encoder must be 'small_cnn' or 'features' (got {encoder!r})")
        if depth_group not in obs_groups["policy"]:
            raise ValueError(f"obs_groups['policy'] must list the depth group {depth_group!r}: {obs_groups['policy']}")
        nn.Module.__init__(self)  # not ActorCriticRecurrent's: its layers (GRU over everything, recurrent critic) are not ours
        self.obs_groups = obs_groups
        self.depth_group = depth_group
        self.encoder_kind = encoder
        self.proprio_groups = [g for g in obs_groups["policy"] if g != depth_group]
        self.state_dependent_std = False
        self.actor_obs_normalization = False
        self.critic_obs_normalization = False
        n_proprio = sum(obs[g].shape[-1] for g in self.proprio_groups)
        self.n_proprio = n_proprio  # first-layer columns a warm start copies from the parent (train.py freeze)
        n_critic = sum(obs[g].shape[-1] for g in obs_groups["critic"])
        depth_width = obs[depth_group].shape[-1]
        if encoder == "small_cnn":
            if depth_width != depth_h * depth_w:
                raise ValueError(f"the {depth_group!r} group has {depth_width} values per env, but depth_h x depth_w is "
                                 f"{depth_h}x{depth_w}={depth_h * depth_w} (set agent.policy.depth_h/depth_w to env.depth.image)")
            self.depth_encoder = DepthEncoder(depth_h, depth_w, depth_latent, tuple(depth_channels), depth_near, depth_far)
            feature_dim = depth_latent
            print(f"Depth encoder: {self.depth_encoder}")
        else:
            feature_dim = depth_width
        self.visual_proj = nn.Sequential(nn.Linear(feature_dim, visual_proj_dim), nn.ELU())
        self.memory_a = Memory(visual_proj_dim, rnn_hidden_dim, rnn_num_layers, rnn_type)
        self.actor = MLP(n_proprio + rnn_hidden_dim, num_actions, list(actor_hidden_dims), activation)
        self.critic = MLP(n_critic, 1, list(critic_hidden_dims), activation)
        print(f"Actor RNN (picture only): {self.memory_a}\nActor MLP: {self.actor}\nCritic MLP: {self.critic}")
        self.noise_std_type = noise_std_type
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {noise_std_type}. Should be 'scalar' or 'log'")
        self.distribution = None
        self._trunk_hooks: list = []
        torch.distributions.Normal.set_default_validate_args(False)

    # -- forward pieces ------------------------------------------------------------------------------------------
    def _proprio(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[g] for g in self.proprio_groups], dim=-1)

    def _actor_input(self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state=None) -> torch.Tensor:
        picture = obs[self.depth_group]
        feature = self.depth_encoder(picture) if self.encoder_kind == "small_cnn" else picture
        h = self.memory_a(self.visual_proj(feature), masks, hidden_state).squeeze(0)
        proprio = self._proprio(obs)
        if masks is not None:  # the GRU output is already unpadded; the proprio must be too, in the same way
            proprio = unpad_trajectories(proprio, masks).squeeze(0)
        return torch.cat((proprio, h), dim=-1)

    def act(self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state=None) -> torch.Tensor:
        self._update_distribution(self._actor_input(obs, masks, hidden_state))  # the base applies self.actor itself
        return self.distribution.sample()

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        return self.actor(self._actor_input(obs))

    def evaluate(self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state=None) -> torch.Tensor:
        x = self.get_critic_obs(obs)
        if masks is not None:
            x = unpad_trajectories(x, masks).squeeze(0)
        return self.critic(x)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        self.memory_a.reset(dones)

    def get_hidden_states(self):
        hidden = self.memory_a.hidden_state
        if hidden is None:
            return None, None
        ref = hidden[0] if isinstance(hidden, tuple) else hidden
        return hidden, ref.new_zeros(1, ref.shape[1], 1)  # the critic has no memory; storage still wants a tensor

    def update_normalization(self, obs: TensorDict) -> None:
        return None

    # -- warm-start schedule -------------------------------------------------------------------------------------
    def freeze_actor_trunk(self, frozen: bool = True, keep_columns: int = 0) -> None:
        """Freeze what a warm start copied into the actor (MLP, noise) so only the picture path and the new columns learn.

        ``keep_columns``: the first-layer columns that belong to the parent (the proprio inputs); their gradient is zeroed while the
        new columns on the right stay trainable. ``frozen=False`` restores everything. The critic is never frozen.
        """
        for handle in self._trunk_hooks:
            handle.remove()
        self._trunk_hooks = []
        for name, param in self.actor.named_parameters():
            first_layer_weight = name.endswith("0.weight")
            param.requires_grad_(not frozen or first_layer_weight)
            if frozen and first_layer_weight and keep_columns > 0:
                def zero_parent_columns(grad, k=keep_columns):
                    grad = grad.clone()
                    grad[:, :k] = 0.0
                    return grad

                self._trunk_hooks.append(param.register_hook(zero_parent_columns))
        for std in ("std", "log_std"):
            if hasattr(self, std):
                getattr(self, std).requires_grad_(not frozen)


def register_with_runner() -> None:
    """Make ``class_name: ActorCriticDepthRecurrent`` resolvable. RSL-RL's runner builds the policy with
    ``eval(class_name)`` in its own module, which only knows its own classes; no RSL-RL file is edited. Idempotent."""
    import rsl_rl.runners.on_policy_runner as runner_module

    runner_module.ActorCriticDepthRecurrent = ActorCriticDepthRecurrent
    runner_module.ActorCriticPerceptive = ActorCriticPerceptive
