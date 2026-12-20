# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
@brief Resolve a training profile against the REAL env/agent config, the way train.py does (needs Isaac Lab / Kit).

@details ``resolve_cfgs`` performs the same Hydra step as ``isaaclab_tasks.utils.hydra.hydra_task_config``: the registered
env config is converted to a dict, the Hydra overrides are composed over it (an unknown key or a type change raises
here), and the result is applied with ``from_dict``. No simulation is created. Used by ``check_profile.py`` and the
Isaac-level tests, so a profile that Hydra would reject at launch is rejected in seconds instead.
"""

from __future__ import annotations

AGENT_ENTRY_POINT = "rsl_rl_cfg_entry_point"


def resolve_cfgs(task: str, hydra_overrides: list[str]):
    """
    @brief The (env_cfg, agent_cfg) after applying ``hydra_overrides`` exactly as training does.

    @param task Registered Gym task name, e.g. Quadruped-Locomotion-Go2.
    @param hydra_overrides Hydra key=value overrides (env.* / agent.*).
    @return (env_cfg, agent_cfg) with the overrides applied.
    @throws Exception Hydra raises for an unknown key or a type change.
    """
    import quadruped_go2_locomotion  # noqa: F401  (registers the Gym tasks, as train.py does)
    from hydra import compose, initialize
    from isaaclab.envs.utils.spaces import replace_strings_with_env_cfg_spaces
    from isaaclab.utils import replace_strings_with_slices
    from isaaclab_tasks.utils.hydra import register_task_to_hydra
    from omegaconf import OmegaConf

    env_cfg, agent_cfg = register_task_to_hydra(task, AGENT_ENTRY_POINT)
    with initialize(version_base="1.3", config_path=None):
        composed = compose(config_name=task, overrides=hydra_overrides)
    cfg = replace_strings_with_slices(OmegaConf.to_container(composed, resolve=True))
    env_cfg.from_dict(cfg["env"])
    env_cfg = replace_strings_with_env_cfg_spaces(env_cfg)
    agent_cfg.from_dict(cfg["agent"])
    return env_cfg, agent_cfg
