# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac-level tests: a training profile must resolve, on the REAL env config, to what it claims to train.

Three layers, none of which trains anything:
1. every override of every shipped profile is accepted by Hydra on the real config (a stale key such as the removed
   ``robot_mass.params.mass_distribution_params`` fails here, not 30 s into an Isaac boot);
2. a profile that claims to reproduce a recorded run (``models/*/params/env.yaml``) resolves to that run's config, except
   for the differences listed in KNOWN_DIFFS with a reason;
3. the observation widths the resolved env builds equal the input widths of the checkpoint that profile resumes
   (iter4: 47 / 50, obs-stacking: 288 / 306), via ``src/training/check_profile.py`` (one Kit process per case).

Needs Isaac Sim, so it is skipped unless RUN_ISAAC_TESTS=1. Run it in the health-check's testing container (never your main one):
    docker exec -e RUN_ISAAC_TESTS=1 -e PYTHONDONTWRITEBYTECODE=1 quadruped_go2_locomotion_testing \\
        /workspace/isaaclab/_isaac_sim/python.sh -m pytest src/training/tests/test_profile_isaac.py -q -p no:cacheprovider
"""

import glob
import json
import math
import os
import re
import subprocess
import sys

import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.join(HERE, "..")
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, TRAINING)
import train_profile as tp  # noqa: E402
from profile_resolve import resolve_cfgs  # noqa: E402  (imports Isaac Lab lazily, only when called)

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_ISAAC_TESTS") != "1",
    reason="needs Isaac Sim: set RUN_ISAAC_TESTS=1 and run in the testing container (see the module docstring)",
)

PROFILE_FILES = sorted(glob.glob(os.path.join(TRAINING, "profiles", "*.yaml")))


# The `isaac_app` fixture (one headless Kit per pytest process) lives in conftest.py.


def phase_cases():
    cases = []
    for path in PROFILE_FILES:
        prof = tp.load_profile(path)
        for i, phase in enumerate(prof.phases):
            cases.append(pytest.param(path, i, id=f"{os.path.basename(path)[:-5]}:{phase.name}"))
    return cases


# ------------------------------------------------------------------------------------------------------------------
# 1. every shipped override is accepted by Hydra on the real config
# ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("path,phase_idx", phase_cases())
def test_every_override_of_every_shipped_profile_resolves(isaac_app, path, phase_idx):
    prof = tp.load_profile(path)
    overrides = tp.format_overrides(tp.effective_overrides(prof, phase_idx))
    resolve_cfgs(prof.task, overrides)  # Hydra raises on an unknown key or a type change


# ------------------------------------------------------------------------------------------------------------------
# 2. a profile reproduces the run it claims to
# ------------------------------------------------------------------------------------------------------------------
RECORDED = {
    "iter4_realistic": "models/11_18_26_iter4_realistic/params/env.yaml",
    "obs_stacking_with_height": "models/11_24_26_obs_stacking_with_height/params/env.yaml",
}

# Parts of the env config that decide the policy's input, the dynamics it trains in, and what it is rewarded for.
SCOPES = [
    "observations", "commands", "actions", "rewards", "events", "terminations", "curriculum",
    "decimation", "episode_length_s", "sim.dt",
]
ACTUATOR_FIELDS = (
    "stiffness", "damping", "effort_limit", "saturation_effort", "velocity_limit", "velocity_limit_sim", "armature",
    "friction",
)

# {profile: [(dotted-path regex, reason, predicate(recorded, resolved_now))]}. A recorded value the profile does NOT reproduce is
# allowed only when it matches an entry here AND the predicate holds on the actual values, so a real regression (say
# history_length silently becoming 6) is never hidden by a loose pattern. Anything else fails.
def _is(suffix):
    return lambda r, n: isinstance(r, str) and isinstance(n, str) and r.endswith(suffix[0]) and n.endswith(suffix[1])


_CRITIC_CMD = (
    r"observations\.critic\.velocity_commands\.func",
    "commands_obs(command_dim=6) is generated_commands; the wrapper exists so a profile can choose the width",
    _is(("generated_commands", "commands_obs")),
)
KNOWN_DIFFS: dict[str, list[tuple]] = {
    "iter4_realistic": [
        (
            r"observations\.(policy|critic)\.history_length",
            "recorded None = no history buffer; one frame is the same 47/50-wide vector (width checked by "
            "test_obs_widths_match_the_checkpoint, for history_length 1 and 0)",
            lambda r, n: r is None and n in (0, 1),
        ),
        (
            r"observations\.policy\.joint_vel\.func",
            "JointVelFiltered(noise_amp=1.5, cutoff_hz=0.0) is joint_vel_rel + uniform +-1.5 noise, no filter "
            "(the params are asserted in test_iter4_joint_vel_is_raw_with_the_old_noise)",
            _is(("logged_joint_vel_rel", "JointVelFiltered")),
        ),
        (
            r"observations\.policy\.joint_vel\.noise",
            "the same +-1.5 uniform noise, now added inside JointVelFiltered (noise=None on the term)",
            lambda r, n: n is None and isinstance(r, dict) and r.get("n_min") == -1.5 and r.get("n_max") == 1.5,
        ),
        _CRITIC_CMD,
    ],
    "obs_stacking_with_height": [_CRITIC_CMD],
}


def _norm(v):
    if isinstance(v, str) and ":" in v and "." in v.split(":")[0]:
        return v.split(":")[-1]  # "pkg.mod:name" -> "name": the module path was renamed by the src/ reorganisation
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def _leaves(recorded, now, path, out):
    if isinstance(recorded, dict):
        if not isinstance(now, dict):
            out.append((path, recorded, now))
            return
        for k, v in recorded.items():
            if k not in now:
                out.append((f"{path}.{k}" if path else k, v, "<absent>"))
            else:
                _leaves(v, now[k], f"{path}.{k}" if path else k, out)
    elif isinstance(recorded, (list, tuple)):
        if not isinstance(now, (list, tuple)) or len(now) != len(recorded):
            out.append((path, recorded, now))
            return
        for i, (a, b) in enumerate(zip(recorded, now)):
            _leaves(a, b, f"{path}[{i}]", out)
    else:
        a, b = _norm(recorded), _norm(now)
        same = math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9) if isinstance(a, float) and isinstance(b, (int, float)) else a == b
        if not same:
            out.append((path, recorded, now))


def _scope(d, dotted):
    for seg in dotted.split("."):
        d = d.get(seg, {}) if isinstance(d, dict) else {}
    return d


def parity_diffs(profile_name: str):
    path = os.path.join(TRAINING, "profiles", f"{profile_name}.yaml")
    prof = tp.load_profile(path)
    last = len(prof.phases) - 1
    env_cfg, _ = resolve_cfgs(prof.task, tp.format_overrides(tp.effective_overrides(prof, last)))
    now = env_cfg.to_dict()
    with open(os.path.join(REPO, RECORDED[profile_name])) as f:
        recorded = yaml.load(f, Loader=yaml.UnsafeLoader)  # isaaclab dumps python tuples; the file is our own artefact
    diffs = []
    for scope in SCOPES:
        _leaves(_scope(recorded, scope), _scope(now, scope), scope, diffs)
    actuators_now = _scope(now, "scene.robot.actuators")
    for group, spec in _scope(recorded, "scene.robot.actuators").items():
        for field in ACTUATOR_FIELDS:
            if field in spec:
                _leaves(spec[field], actuators_now.get(group, {}).get(field, "<absent>"),
                        f"scene.robot.actuators.{group}.{field}", diffs)
    known = KNOWN_DIFFS[profile_name]
    return [
        (p, a, b)
        for p, a, b in diffs
        if not any(re.fullmatch(rx, p) and pred(a, b) for rx, _reason, pred in known)
    ]


@pytest.mark.parametrize("profile_name", sorted(RECORDED))
def test_profile_reproduces_the_run_it_claims(isaac_app, profile_name):
    diffs = parity_diffs(profile_name)
    assert not diffs, f"{profile_name} does not reproduce {RECORDED[profile_name]}:\n" + "\n".join(
        f"  {p}: recorded {a!r}, resolved now {b!r}" for p, a, b in diffs
    )


def test_iter4_joint_vel_is_raw_with_the_old_noise(isaac_app):
    prof = tp.load_profile(os.path.join(TRAINING, "profiles", "iter4_realistic.yaml"))
    env_cfg, _ = resolve_cfgs(prof.task, tp.format_overrides(tp.effective_overrides(prof, len(prof.phases) - 1)))
    term = env_cfg.observations.policy.joint_vel
    assert term.params["noise_amp"] == 1.5 and term.params["cutoff_hz"] == 0.0
    assert term.noise is None  # JointVelFiltered adds the noise itself; the manager must not add more
    assert env_cfg.observations.policy.velocity_commands.params["command_dim"] == 5
    assert tuple(env_cfg.commands.base_velocity.ranges.height) == (0.337, 0.337)


# ------------------------------------------------------------------------------------------------------------------
# 3. observation widths == the checkpoint's input widths (one Kit process per case)
# ------------------------------------------------------------------------------------------------------------------
WIDTH_CASES = [
    pytest.param("iter4_realistic", "models/11_18_26_iter4_realistic/model_24999.pt", 47, 50, [], id="iter4"),
    pytest.param(
        "iter4_realistic", "models/11_18_26_iter4_realistic/model_24999.pt", 47, 50,
        ["env.observations.policy.history_length=0", "env.observations.critic.history_length=0"],
        id="iter4-history0",
    ),
    pytest.param(
        "obs_stacking_with_height", "models/11_24_26_obs_stacking_with_height/model_24999.pt", 288, 306, [],
        id="obs_stacking",
    ),
]


@pytest.mark.parametrize("profile_name,checkpoint,actor,critic,extra", WIDTH_CASES)
def test_obs_widths_match_the_checkpoint(profile_name, checkpoint, actor, critic, extra):
    cmd = [
        sys.executable, os.path.join(TRAINING, "check_profile.py"), "--profile", profile_name,
        "--checkpoint", os.path.join(REPO, checkpoint), *extra,
    ]
    done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("{")]
    assert lines, f"check_profile printed no result (rc={done.returncode}):\n{done.stdout[-1500:]}\n{done.stderr[-1500:]}"
    result = json.loads(lines[-1])
    assert done.returncode == 0, f"check_profile failed: {result}"
    assert result["policy_obs"] == actor and result["critic_obs"] == critic, result
    assert result["checkpoint_actor_in"] == actor and result["checkpoint_critic_in"] == critic, result


@pytest.mark.parametrize("profile_name,critic", [("rough_a", 306), ("rough_b_critic", 501)])
def test_rough_profiles_differ_only_in_the_critic_width(profile_name, critic):
    """Train A (blind critic, 306) and Train B (heightmap critic, 501) share the 288-input actor."""
    cmd = [
        sys.executable, os.path.join(TRAINING, "check_profile.py"), "--profile", profile_name,
        "--task", "Quadruped-Locomotion-Go2-Rough",
    ]
    done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("{")]
    assert lines, f"check_profile printed no result:\n{done.stdout[-1500:]}\n{done.stderr[-1500:]}"
    result = json.loads(lines[-1])
    assert done.returncode == 0, result
    assert result["policy_obs"] == 288 and result["critic_obs"] == critic, result


def test_the_depth_profile_gives_the_actor_proprio_plus_latent_and_the_critic_the_terrain_group():
    """Train C: actor = 288 stacked proprio + the 32-d depth latent; 6360 = 106x60 pixels are encoded, not fed raw; critic 501 as in B."""
    cmd = [sys.executable, os.path.join(TRAINING, "check_profile.py"), "--profile", "rough_c_vision"]
    done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("{")]
    assert lines, f"check_profile printed no result:\n{done.stdout[-1500:]}\n{done.stderr[-1500:]}"
    result = json.loads(lines[-1])
    assert done.returncode == 0, result
    assert result["depth_pixels"] == 106 * 60, result
    assert result["policy_obs"] == 288 + 32 and result["critic_obs"] == 501, result


def test_the_critic_may_read_the_terrain_group_and_the_actor_does_not():
    """Step 7: `agent.obs_groups.critic=[critic,terrain]` widens only the critic, by 187 heights + 4 contacts + 4 clearances."""
    cmd = [
        sys.executable, os.path.join(TRAINING, "check_profile.py"), "--profile", "obs_stacking_with_height",
        "--task", "Quadruped-Locomotion-Go2-Rough", "agent.obs_groups.critic=[critic,terrain]",
    ]
    done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("{")]
    assert lines, f"check_profile printed no result:\n{done.stdout[-1500:]}\n{done.stderr[-1500:]}"
    result = json.loads(lines[-1])
    assert done.returncode == 0, result
    assert (result["policy_obs"], result["critic_obs"]) == (288, 306 + 195), result


def test_a_wrong_architecture_is_reported_before_training():
    """The failure that started this: iter4's 47-input checkpoint against a 6-frame environment."""
    cmd = [
        sys.executable, os.path.join(TRAINING, "check_profile.py"), "--profile", "iter4_realistic",
        "--checkpoint", os.path.join(REPO, "models/11_18_26_iter4_realistic/model_24999.pt"),
        "env.observations.policy.history_length=6", "env.observations.critic.history_length=6",
    ]
    done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("{")]
    assert lines, f"check_profile printed no result:\n{done.stdout[-1500:]}\n{done.stderr[-1500:]}"
    result = json.loads(lines[-1])
    assert done.returncode == 1 and result["ok"] is False, result
    assert (result["policy_obs"], result["critic_obs"]) == (282, 300), result  # 47 * 6 and 50 * 6
    assert (result["checkpoint_actor_in"], result["checkpoint_critic_in"]) == (47, 50), result
    assert "do not match" in result["error"]


@pytest.mark.parametrize("profile_name", ["iter4_realistic", "iter5_gait_yaw", "obs_stacking_with_height"])
def test_forwarded_architecture_keeps_play_free_of_observation_noise(isaac_app, profile_name):
    """run_sim2sim_eval.sh --profile forwards the architecture overrides to play.py. They must build the policy's
    input (width, filter) without re-enabling the joint-velocity noise the PLAY config switches off."""
    prof = tp.load_profile(os.path.join(TRAINING, "profiles", f"{profile_name}.yaml"))
    arch = tp.format_overrides(tp.arch_overrides(prof, len(prof.phases) - 1))
    play, _ = resolve_cfgs("Quadruped-Locomotion-Go2-Play", arch)
    train, _ = resolve_cfgs(prof.task, tp.format_overrides(tp.effective_overrides(prof, len(prof.phases) - 1)))
    assert play.observations.policy.joint_vel.params["noise_amp"] == 0.0
    assert play.observations.policy.joint_vel.params["cutoff_hz"] == train.observations.policy.joint_vel.params["cutoff_hz"]
    assert play.observations.policy.velocity_commands.params["command_dim"] == (
        train.observations.policy.velocity_commands.params["command_dim"]
    )
    assert play.observations.policy.history_length == train.observations.policy.history_length


def test_manual_command_override_steps_before_any_command_is_set(isaac_app):
    """play.py --manual_commands enables the override, then steps before the slider has written its first value. The
    command the term holds at that moment must be as wide as the command buffer (it was 5 against 6: RuntimeError at
    mdp/commands.py `self.vel_command_b[:] = self.manual_command`)."""
    import gymnasium as gym
    import torch

    prof = tp.load_profile(os.path.join(TRAINING, "profiles", "iter4_realistic.yaml"))
    arch = tp.format_overrides(tp.arch_overrides(prof, len(prof.phases) - 1))
    env_cfg, _ = resolve_cfgs("Quadruped-Locomotion-Go2-Play", arch)
    env_cfg.scene.num_envs = 2
    env = gym.make("Quadruped-Locomotion-Go2-Play", cfg=env_cfg)
    env.reset()
    term = env.unwrapped.command_manager.get_term("base_velocity")
    term.enable_manual_override()  # exactly what play.py does; no set_manual_command yet
    env.step(torch.zeros(env.unwrapped.num_envs, env.unwrapped.action_manager.total_action_dim, device=env.unwrapped.device))
    cmd = term.command
    assert cmd.shape == (2, 6)
    assert torch.allclose(cmd[:, :5], torch.zeros(2, 5, device=cmd.device))
    assert torch.allclose(cmd[:, 5], torch.full((2,), float(term.cfg.nominal_height), device=cmd.device))
    env.close()


@pytest.mark.parametrize("profile_name,policy_obs,depth", [("rough_b_iter4", 47, False), ("rough_c_iter4", 47 + 64, True)])
def test_the_iter4_rough_profiles_fit_the_iter4_warm_start(profile_name, policy_obs, depth):
    """B-iter4 (blind) and C-iter4 (depth): the actor MLP reads iter4's 47 proprio inputs (+ the 64-wide GRU output for C), the critic
    reads critic 50 + terrain 195 = 245, and iter4's checkpoint (47 / 50 inputs) is a valid warm-start parent for both."""
    cmd = [sys.executable, os.path.join(TRAINING, "check_profile.py"), "--profile", profile_name, "--phase", "1"]
    done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("{")]
    assert lines, f"check_profile printed no result:\n{done.stdout[-1500:]}\n{done.stderr[-1500:]}"
    result = json.loads(lines[-1])
    assert done.returncode == 0, result
    assert result["proprio_obs"] == 47 and result["policy_obs"] == policy_obs and result["critic_obs"] == 245, result
    assert (result["parent_actor_in"], result["parent_critic_in"]) == (47, 50), result
    assert ("depth_pixels" in result) == depth, result
