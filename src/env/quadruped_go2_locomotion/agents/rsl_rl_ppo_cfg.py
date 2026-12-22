# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoActorCriticRecurrentCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 100
    # New experiment dir: this policy drops base_lin_vel from the actor and STACKS the last HISTORY_LENGTH (=6) frames,
    # so the actor input is 48*6=288 and the critic 51*6=306. The changed input dim makes it NOT resume-compatible with
    # the single-frame iter3/iter4 checkpoints (nor the old 50-dim / kp-25 ones); it must train from scratch.
    experiment_name = "go2_obs_stacking_with_height"
    empirical_normalization = True
    # Asymmetric actor-critic: the actor sees only the hardware-available `policy` group (no base_lin_vel);
    # the critic sees the privileged `critic` group (includes base_lin_vel). The critic is discarded at
    # deploy. See ObservationsCfg.PolicyCfg / CriticCfg in env_cfg.py.
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_hidden_dims=[256, 512, 128],
        critic_hidden_dims=[256, 512, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        normalize_advantage_per_mini_batch=False,
        value_loss_coef=0.5,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0075, #NOTE 0.00275 is stable value
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class RslRlPpoActorCriticDepthCfg(RslRlPpoActorCriticRecurrentCfg):
    """``ActorCriticDepthRecurrent`` (``agents/actor_critic_depth.py``): the actor reads a depth image through a CNN, then a GRU."""

    class_name: str = "ActorCriticDepthRecurrent"
    depth_group: str = "depth"
    """Observation group holding the flattened image; it must also be listed in ``obs_groups["policy"]``."""
    depth_h: int = 60
    depth_w: int = 106
    """Image size; must equal ``env.depth.image`` (checked when the env is built)."""
    depth_latent: int = 32
    depth_channels: list[int] = [16, 32, 32]
    depth_near: float = 0.28
    depth_far: float = 2.0
    """Sensor range in metres; the encoder scales depth by ``depth_far``."""
    visual_proj_dim: int = 128
    """``ActorCriticPerceptive`` only: width of the Linear that sits between the encoder and the GRU (ignored by the older class)."""
    encoder: str = "small_cnn"
    """``ActorCriticPerceptive`` only: ``small_cnn`` (pixels -> in-policy CNN) or ``features`` (the depth group already holds a
    feature vector, e.g. precomputed DeFM features). A profile selects the new class with ``agent.policy.class_name=ActorCriticPerceptive``."""


@configclass
class PPORunnerVisionCfg(PPORunnerCfg):
    """Train C: the actor sees depth (CNN + GRU), the critic keeps Train B's privileged terrain group."""

    experiment_name = "go2_rough_c_vision"
    obs_groups = {"policy": ["policy", "depth"], "critic": ["critic", "terrain"]}
    policy = RslRlPpoActorCriticDepthCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_obs_normalization=False,  # A and B resolve these to unset (off); C matches so only the critic input and the depth differ
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 512, 128],
        critic_hidden_dims=[256, 512, 128],
        activation="elu",
        rnn_type="gru",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
    )
