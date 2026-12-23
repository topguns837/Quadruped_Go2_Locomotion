# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""``play.py --profile <name>``: expand a training profile into the arguments play already takes.

The profile supplies the task, its run folder as the checkpoint and, for a depth profile, the camera overrides. It also hands over
the keys that decide which network class is built and which observation groups its actor reads (``agent.policy.*``,
``agent.obs_groups.policy``: ``ActorCriticPerceptive``, ``encoder: features``, ``[policy, terrain]`` for the teacher); the
checkpoint's ``params/env.yaml`` records the environment only, so nothing else would tell play how to build the network.
Everything else about the policy's input comes from the run's recorded ``params/env.yaml`` (policy_interface.py).
Nothing outside the standard library is imported until ``--profile`` is actually used.
"""

from __future__ import annotations

import os
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO = os.path.dirname(_SRC)
# Any of these already says which checkpoint to play, so the profile's run folder is not added.
_CHECKPOINT_FLAGS = ("--checkpoint", "--load_run", "--experiment_name", "--deploy_profile", "--use_pretrained_checkpoint")


class ProfileArgError(ValueError):
    """``--profile`` cannot be expanded."""


def _has(argv: list[str], flag: str) -> bool:
    return any(a == flag or a.startswith(flag + "=") for a in argv)


def _take_profile(argv: list[str]) -> tuple[str | None, list[str]]:
    for i, arg in enumerate(argv):
        if arg.startswith("--profile="):
            return arg.split("=", 1)[1], argv[:i] + argv[i + 1 :]
        if arg == "--profile":
            if i + 1 >= len(argv):
                raise ProfileArgError("--profile needs a value: a name from src/training/profiles/ or a .yaml path")
            return argv[i + 1], argv[:i] + argv[i + 2 :]
    return None, argv


def expand(argv: list[str]) -> list[str]:
    """``argv`` with ``--profile X`` replaced by what it stands for. Explicit arguments win."""
    name, rest = _take_profile(list(argv))
    if name is None:
        return rest
    sys.path.insert(0, os.path.join(_SRC, "training"))
    import train_profile as tp

    path = tp.resolve_profile_path(name)
    if not os.path.isfile(path):
        raise ProfileArgError(f"training profile '{name}' not found at {path}")
    try:
        profile = tp.load_profile(path)
    except tp.ProfileError as e:
        raise ProfileArgError(str(e)) from e

    added: list[str] = []
    if not _has(rest, "--task"):
        added.append(f"--task={profile.task}-Play")
    selected = any(_has(rest, f) for f in _CHECKPOINT_FLAGS) or _has(rest, "agent.experiment_name")
    if not selected:
        added += ["--checkpoint", os.path.join(_REPO, "logs", "rsl_rl", profile.experiment_name, profile.run_dir)]
    given = {a.split("=", 1)[0].lstrip("+~") for a in rest}
    last = tp.effective_overrides(profile, len(profile.phases) - 1)
    if profile.perception:
        added += tp.format_overrides({k: v for k, v in last.items() if k.startswith("env.depth.") and k not in given})
    network = {k: v for k, v in last.items() if (k.startswith("agent.policy.") or k == "agent.obs_groups.policy") and k not in given}
    added += tp.format_overrides(network)
    return added + rest
