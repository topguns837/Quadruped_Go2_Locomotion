# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="Quadruped-Locomotion-Go2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:QuadrupedLocomotionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Quadruped-Locomotion-Go2-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:QuadrupedLocomotionEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# Blind locomotion on the terrain.yaml grid (docs/perceptive_locomotion_plan.md, Part 4a).
for _suffix, _cfg in (("", "QuadrupedLocomotionRoughEnvCfg"), ("-Play", "QuadrupedLocomotionRoughEnvCfg_PLAY")):
    gym.register(
        id=f"Quadruped-Locomotion-Go2-Rough{_suffix}",
        entry_point=f"{__name__}.rough_env_cfg:RoughEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rough_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        },
    )

# Depth-enabled locomotion (docs/perceptive_locomotion_plan.md). The env class builds the camera from env.depth.
for _suffix, _cfg in (("", "QuadrupedLocomotionVisionEnvCfg"), ("-Play", "QuadrupedLocomotionVisionEnvCfg_PLAY")):
    gym.register(
        id=f"Quadruped-Locomotion-Go2-Rough-Vision{_suffix}",
        entry_point=f"{__name__}.vision_env_cfg:VisionEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.vision_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerVisionCfg",
        },
    )
