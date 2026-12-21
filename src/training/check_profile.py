# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pre-flight: does this training profile build the network input the checkpoint it resumes expects?

Resolves the profile's Hydra overrides on the real env config (as training does), builds the environment with a few envs,
reads the observation widths the policy (actor) and critic groups actually produce, and, with ``--checkpoint``, compares them
with the checkpoint's first-layer input widths. Prints one JSON line and exits 1 on a mismatch, so a wrong architecture
fails in under a minute instead of after a launch (``size mismatch ... [256, 47] vs [256, 288]``).

    ../IsaacLab/isaaclab.sh -p src/training/check_profile.py --profile iter5_gait_yaw \\
        --checkpoint logs/rsl_rl/go2_kp40_iter5_gait_yaw/run_iter5_gait_yaw/model_24999.pt
    ... [--phase N] [--num_envs 4] [extra Hydra overrides, e.g. env.observations.policy.history_length=0]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import train_profile as tp  # noqa: E402  (pure python)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile", required=True, help="profile name (src/training/profiles/<name>.yaml) or a path")
    parser.add_argument("--phase", type=int, default=None, help="1-based phase whose overrides to use (default: the last)")
    parser.add_argument("--checkpoint", default=None, help="model_N.pt whose input widths must match the observations")
    parser.add_argument("--task", default=None, help="gym task to build instead of the profile's (e.g. its Rough variant)")
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("overrides", nargs="*", help="extra Hydra key=value overrides, applied after the profile's")
    args = parser.parse_args()

    profile = tp.load_profile(tp.resolve_profile_path(args.profile))
    phase_idx = (args.phase - 1) if args.phase else len(profile.phases) - 1
    overrides = tp.format_overrides(tp.effective_overrides(profile, phase_idx)) + list(args.overrides)

    from isaaclab.app import AppLauncher

    AppLauncher(headless=True)  # keep the app alive for the process; it is never closed (see the os._exit below)
    result: dict = {"profile": profile.experiment_name, "phase": phase_idx + 1, "ok": False}
    code = 1
    try:
        import gymnasium as gym
        import torch
        from profile_resolve import resolve_cfgs

        task = args.task or profile.task
        env_cfg, agent_cfg = resolve_cfgs(task, overrides)
        env_cfg.scene.num_envs = args.num_envs
        env = gym.make(task, cfg=env_cfg)
        dims = env.unwrapped.observation_manager.group_obs_dim
        groups = agent_cfg.to_dict()["obs_groups"]  # the critic may read several groups (e.g. critic + terrain)
        result["policy_obs"] = sum(int(dims[g][0]) for g in groups["policy"])
        result["critic_obs"] = sum(int(dims[g][0]) for g in groups["critic"])
        env.close()
        result["ok"] = True
        if args.checkpoint:
            state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
            result["checkpoint_actor_in"] = int(state["actor.0.weight"].shape[1])
            result["checkpoint_critic_in"] = int(state["critic.0.weight"].shape[1])
            result["ok"] = (result["policy_obs"], result["critic_obs"]) == (
                result["checkpoint_actor_in"], result["checkpoint_critic_in"]
            )
            if not result["ok"]:
                result["error"] = (
                    f"observation widths policy/critic {result['policy_obs']}/{result['critic_obs']} do not match the "
                    f"checkpoint's input widths {result['checkpoint_actor_in']}/{result['checkpoint_critic_in']}"
                )
        code = 0 if result["ok"] else 1
    except Exception as exc:  # noqa: BLE001 -- report any failure as the result line, not a traceback-only exit
        result["error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(result), flush=True)
    sys.stdout.flush()
    os._exit(code)  # closing Kit can hang or swallow the exit status; leave with the real one
    return code  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
