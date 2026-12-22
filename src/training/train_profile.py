# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Declarative, phased training profiles for the Go2 locomotion task.

A training profile is a YAML file (``src/training/profiles/<name>.yaml``) describing an ordered list of training
*phases*. The top-level ``num_phases`` declares how many (1 = a single-phase run) and the ``phases:`` list defines each
one; the two must agree. Each phase runs for a number of iterations, optionally in batches, with its own set of config overrides
expressed as Hydra dotted paths (``env.events.*``, ``env.rewards.*``, ``env.curriculum.difficulty.params.*``,
``agent.*``). Phases chain by *resume*: phase k continues from phase k-1's final checkpoint in the same run folder,
so the curriculum, terrain levels and optimiser state carry over (exactly how the iter4 clean -> realistic re-ramp
was run by hand).

This module is PURE Python (no torch / Isaac Sim imports) so it can be unit-tested on any interpreter. It builds
``src/training/train_batched.sh`` command lines and, as a CLI (``python src/training/train_profile.py --profile <name>``),
runs them in sequence -- reusing all of train_batched.sh's batched-resume, curriculum save/restore and
memory-release machinery.

Scope (by design): overrides may only target Hydra-reachable fields on ``env.*`` / ``agent.*``. The profile IS the
training configuration, so it can set the network's input (``env.observations.{policy,critic}.history_length``, the
command width and the joint-velocity noise/filter) and the actuator gains
(``env.scene.robot.actuators.{hip_thigh,calves}.{stiffness,damping}``); the code resolves them when training starts.
A few values stay fixed because deploy safety and hardware parity depend on them (actuator limits and armature, the
PhysX speed limit, the flat observation layout deploy mirrors); a profile that tries to set one fails fast (see
``_FIXED_SEGMENTS``). Two consistency rules catch half-set architectures: history_length on both observation groups,
and each gain on both actuator groups.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

import yaml

# sensor_config lives in src/common (shared by training, play, sim2sim and deploy)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import sensor_config  # noqa: E402

# ----------------------------------------------------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------------------------------------------------

DEFAULT_TASK = "Quadruped-Locomotion-Go2"
DEFAULT_VISION_TASK = "Quadruped-Locomotion-Go2-Rough-Vision"
DEPTH_BACKENDS = ("raycast", "rtx")
_PERCEPTION_KEYS = {"sensor", "backend"}
_DEPTH_PREFIX = "env.depth."
TRAIN_BATCHED = "src/training/train_batched.sh"

_PHASE_KEYS = {"name", "iterations", "batched", "batch_iterations", "num_envs", "seed", "overrides", "terrain"}
_TOPLEVEL_KEYS = {
    "experiment_name", "run_dir", "task", "num_envs", "seed", "dashboard", "viewer", "dashboard_output",
    "headless", "rendering_mode", "livestream", "max_fails",
    "overrides", "num_phases", "phases", "perception", "probe", "warm_start", "terrain",
}
RENDERING_MODES = ("performance", "balanced", "quality")
LIVESTREAM_MODES = (1, 2)
DEFAULT_DASHBOARD_OUTPUT = "/tmp/dashboard.png"

# Override heads that Hydra can reach on this task's configs.
_ALLOWED_HEADS = {"env", "agent"}

# Path segments that identify a value a profile may NOT set: deploy safety limits and hardware parity depend on them
# (the actuator limits, the actuator armature, the PhysX joint-speed clamp), the flat observation layout is what deploy and
# sim2sim mirror, and bare kp/kd do not exist on the config (the real keys are actuators.<group>.stiffness / damping).
# Note "armature" is the ACTUATOR constant; the domain-randomisation range lives under env.events.joint_armature.params.
# armature_distribution_params (segments "joint_armature" / "armature_distribution_params"), which is allowed.
_FIXED_SEGMENTS = {
    "effort_limit",
    "saturation_effort",
    "velocity_limit",
    "velocity_limit_sim",
    "armature",
    "kp",
    "kd",
    "flatten_history_dim",
}

# What defines the network's input and the actuator model: the "architecture" a checkpoint is tied to.
_ARCH_PREFIXES = (
    "env.observations.",
    "env.scene.robot.actuators.",
    "env.commands.base_velocity.ranges.height",
    _DEPTH_PREFIX,
)
# Training-time randomisation that also sits under env.observations: NOT architecture. play / sim2sim evaluate without
# observation noise (the PLAY config zeroes it), so forwarding it would switch it back on.
_ARCH_EXCLUDE_SEGMENTS = {"noise_amp", "noise", "latency_ms", "add_noise"}
_HISTORY_KEYS = ("env.observations.policy.history_length", "env.observations.critic.history_length")
_ACTUATOR_GROUPS = ("hip_thigh", "calves")
_GAIN_FIELDS = ("stiffness", "damping")


class ProfileError(ValueError):
    """A training profile is malformed or targets an out-of-scope field."""


@dataclass
class Phase:
    name: str
    iterations: int
    batched: bool = False
    batch_iterations: int | None = None
    num_envs: int | None = None
    seed: int | None = None
    overrides: dict[str, Any] = field(default_factory=dict)
    terrain: str | None = None  # terrain file of this phase (repo-relative); None = the profile's `terrain:`, else the env default


@dataclass
class TrainingProfile:
    experiment_name: str
    run_dir: str
    phases: list[Phase]
    num_phases: int = 1  # declared phase count; load_profile() checks it equals len(phases)
    task: str = DEFAULT_TASK
    num_envs: int | None = None
    seed: int | None = None
    # Live graphs while training: train_batched.sh (re)starts src/common/live_dashboard.py -- which writes a PNG -- at
    # the start of every batch, and opens feh on it. No separate tmux panes needed.
    dashboard: bool = True  # run the live dashboard
    viewer: bool = True  # open feh on the dashboard PNG (only meaningful when dashboard is on)
    dashboard_output: str = DEFAULT_DASHBOARD_OUTPUT  # PNG the dashboard writes / feh shows
    # How the Isaac Sim process is launched. headless=False opens the GUI window (meant for watching with a small
    # num_envs). rendering_mode / livestream / max_fails are passed to train_batched.sh only when set.
    headless: bool = True
    rendering_mode: str | None = None
    livestream: int | None = None
    max_fails: int | None = None
    # `probe: {every: N}`: record the network probe (src/training/network_probe.py) every N iterations. None = off.
    probe_every: int | None = None
    # `warm_start: {checkpoint, difficulty_scale?, freeze_actor_iterations?}`: a FRESH run starts from a trained parent
    # (src/env/.../agents/warm_start.py); train.py ignores it on a resume. None = off.
    warm_start: dict[str, Any] | None = None
    # `terrain:` the terrain file every phase trains on unless the phase has its own (a bare name = a file in terrains/).
    terrain: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)  # applied to every phase (phase wins on conflict)
    # The `perception:` block expanded into env.depth.* overrides (sensor file + backend). Empty = a blind run.
    perception: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------------------------
# Loading & validation
# ----------------------------------------------------------------------------------------------------------------

def load_profile(path: str, sensor: str | None = None, depth_backend: str | None = None) -> TrainingProfile:
    """Parse and validate a training-profile YAML file.

    ``sensor`` and ``depth_backend`` are the CLI's replacements for the same keys of the profile's ``perception:`` block.
    """
    with open(path) as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ProfileError(f"{path}: top level must be a mapping")
    unknown = set(raw) - _TOPLEVEL_KEYS
    if unknown:
        raise ProfileError(f"{path}: unknown top-level key(s) {sorted(unknown)}; allowed {sorted(_TOPLEVEL_KEYS)}")
    for req in ("experiment_name", "run_dir"):
        if not raw.get(req):
            raise ProfileError(f"{path}: '{req}' is required")

    raw_phases = raw.get("phases")
    if not isinstance(raw_phases, list) or not raw_phases:
        raise ProfileError(f"{path}: 'phases' must be a non-empty list")
    num_phases = raw.get("num_phases")
    if num_phases is None:
        raise ProfileError(
            f"{path}: 'num_phases' is required (add `num_phases: {len(raw_phases)}` at the top level; it must equal "
            f"the number of entries under 'phases:')"
        )
    if not _is_int(num_phases) or num_phases < 1:
        raise ProfileError(f"{path}: 'num_phases' must be a positive integer (got {num_phases!r})")
    if num_phases != len(raw_phases):
        raise ProfileError(
            f"{path}: num_phases: {num_phases} but {len(raw_phases)} phase(s) are defined under 'phases:' -- "
            f"make them agree"
        )

    phases: list[Phase] = []
    seen_names: set[str] = set()
    for i, rp in enumerate(raw_phases):
        phases.append(_parse_phase(path, i, rp, seen_names))

    perception = _parse_perception(path, raw, sensor, depth_backend)
    task = str(raw.get("task", DEFAULT_VISION_TASK if perception else DEFAULT_TASK))
    if bool(perception) != task.endswith("-Vision"):
        raise ProfileError(
            f"{path}: task '{task}' " + ("is blind, but the profile has a 'perception:' block; use a -Vision task"
            if perception else "needs a camera, but the profile has no 'perception:' block")
        )

    profile = TrainingProfile(
        perception=perception,
        experiment_name=str(raw["experiment_name"]),
        run_dir=str(raw["run_dir"]),
        task=task,
        num_envs=_opt_int(path, "num_envs", raw.get("num_envs")),
        seed=_opt_int(path, "seed", raw.get("seed")),
        dashboard=_opt_bool(path, "dashboard", raw.get("dashboard"), True),
        viewer=_opt_bool(path, "viewer", raw.get("viewer"), True),
        dashboard_output=_opt_str(path, "dashboard_output", raw.get("dashboard_output"), DEFAULT_DASHBOARD_OUTPUT),
        headless=_opt_bool(path, "headless", raw.get("headless"), True),
        rendering_mode=_opt_choice(path, "rendering_mode", raw.get("rendering_mode"), RENDERING_MODES),
        livestream=_opt_choice(path, "livestream", raw.get("livestream"), LIVESTREAM_MODES),
        max_fails=_opt_positive_int(path, "max_fails", raw.get("max_fails")),
        probe_every=_parse_probe(path, raw.get("probe")),
        warm_start=_parse_warm_start(path, raw.get("warm_start")),
        terrain=_parse_terrain(path, "the profile", raw.get("terrain")),
        overrides=raw.get("overrides") or {},
        num_phases=int(num_phases),
        phases=phases,
    )
    # validate every override path (global + per-phase)
    for src, ov in [("<global>", profile.overrides)] + [(p.name, p.overrides) for p in profile.phases]:
        for dotted in _flatten_map(ov):
            _check_override_path(path, src, dotted)
            if not perception:
                _refuse_depth_override(path, dotted)
    for i, phase in enumerate(profile.phases):
        _check_architecture(path, phase.name, effective_overrides(profile, i))
    _check_terrains(path, profile)
    _check_architecture_is_constant(path, profile)
    return profile


def _parse_perception(path: str, raw: dict, sensor: str | None, depth_backend: str | None) -> dict[str, Any]:
    """The ``env.depth.*`` overrides of the profile's ``perception:`` block, or {} for a blind profile."""
    if "perception" not in raw:
        for flag, value in (("--sensor", sensor), ("--depth_backend", depth_backend)):
            if value is not None:
                raise ProfileError(f"{path}: {flag} needs a depth profile; this one has no 'perception:' block")
        return {}
    block = raw["perception"]
    if not isinstance(block, dict):
        raise ProfileError(f"{path}: 'perception' must be a mapping")
    unknown = set(block) - _PERCEPTION_KEYS
    if unknown:
        raise ProfileError(f"{path}: unknown key(s) {sorted(unknown)} under 'perception'; allowed {sorted(_PERCEPTION_KEYS)}")
    name = sensor or block.get("sensor")
    if not name or not isinstance(name, str):
        raise ProfileError(f"{path}: perception.sensor is required (a name from src/common/sensors/, or a .yaml path)")
    backend = depth_backend or block.get("backend", DEPTH_BACKENDS[0])
    if backend not in DEPTH_BACKENDS:
        raise ProfileError(f"{path}: perception.backend must be one of {list(DEPTH_BACKENDS)} (got {backend!r})")
    try:
        values = sensor_config.load_sensor(name)
    except sensor_config.SensorError as e:
        raise ProfileError(f"{path}: {e}") from e
    return _flatten_map({"sensor": name, "backend": backend, **values}, _DEPTH_PREFIX)


def _refuse_depth_override(path: str, dotted: str) -> None:
    if dotted.startswith(_DEPTH_PREFIX):
        raise ProfileError(
            f"{path}: override '{dotted}' sets a camera value, but the profile has no 'perception:' block (a run is "
            f"blind unless it has one)"
        )


def _parse_phase(path: str, idx: int, rp: Any, seen_names: set[str]) -> Phase:
    if not isinstance(rp, dict):
        raise ProfileError(f"{path}: phase #{idx} must be a mapping")
    unknown = set(rp) - _PHASE_KEYS
    if unknown:
        raise ProfileError(f"{path}: phase #{idx} has unknown key(s) {sorted(unknown)}; allowed {sorted(_PHASE_KEYS)}")
    name = rp.get("name")
    if not name or not isinstance(name, str):
        raise ProfileError(f"{path}: phase #{idx} needs a string 'name'")
    if name in seen_names:
        raise ProfileError(f"{path}: duplicate phase name '{name}'")
    seen_names.add(name)

    iterations = rp.get("iterations")
    if not _is_int(iterations) or iterations <= 0:
        raise ProfileError(f"{path}: phase '{name}' needs a positive integer 'iterations' (got {iterations!r})")

    batched = bool(rp.get("batched", False))
    batch_iterations = rp.get("batch_iterations")
    if batched:
        if not _is_int(batch_iterations) or batch_iterations <= 0:
            raise ProfileError(
                f"{path}: phase '{name}' is batched but 'batch_iterations' is missing/invalid ({batch_iterations!r})"
            )
        if batch_iterations > iterations:
            raise ProfileError(
                f"{path}: phase '{name}' batch_iterations ({batch_iterations}) exceeds its iterations ({iterations})"
            )
    return Phase(
        name=name,
        iterations=int(iterations),
        batched=batched,
        batch_iterations=int(batch_iterations) if batched else None,
        num_envs=_opt_int(path, f"phase '{name}'.num_envs", rp.get("num_envs")),
        seed=_opt_int(path, f"phase '{name}'.seed", rp.get("seed")),
        overrides=rp.get("overrides") or {},
        terrain=_parse_terrain(path, f"phase '{name}'", rp.get("terrain")),
    )


def _check_override_path(path: str, src: str, dotted: str) -> None:
    segments = dotted.split(".")
    head = segments[0]
    if head not in _ALLOWED_HEADS:
        raise ProfileError(
            f"{path}: override '{dotted}' in phase {src} must start with 'env.' or 'agent.' "
            f"(scene.num_envs is set with --num_envs; other heads are not Hydra-reachable here)"
        )
    fixed = _FIXED_SEGMENTS.intersection(segments)
    if fixed:
        raise ProfileError(
            f"{path}: override '{dotted}' in phase {src} targets {sorted(fixed)}, which a profile may not set "
            f"(actuator limits/armature, the PhysX speed limit and the flat observation layout are fixed for deploy "
            f"safety and hardware parity; set gains with actuators.<group>.stiffness / damping)"
        )


def _phase_constant_overrides(profile: TrainingProfile, phase_idx: int) -> dict[str, Any]:
    """What every phase must share: the architecture, plus which observation groups the critic reads (its input width is in
    the checkpoint). The critic's groups are not part of :func:`arch_overrides`: play and sim2sim never use the critic."""
    constant = arch_overrides(profile, phase_idx)
    constant.update(
        {k: v for k, v in effective_overrides(profile, phase_idx).items() if k.startswith("agent.obs_groups.")}
    )
    return constant


def _check_architecture_is_constant(path: str, profile: TrainingProfile) -> None:
    """Phases chain by resume from the previous phase's checkpoint, so every phase must have the same network input and
    actuator model as the first; one that differs would load weights of the wrong shape or train at other gains."""
    first = _phase_constant_overrides(profile, 0)
    for i in range(1, len(profile.phases)):
        arch = _phase_constant_overrides(profile, i)
        if arch != first:
            diff = sorted(k for k in set(first) | set(arch) if first.get(k) != arch.get(k))
            raise ProfileError(
                f"{path}: phase '{profile.phases[i].name}' changes the architecture from phase "
                f"'{profile.phases[0].name}': {diff}. Phases resume from each other's checkpoint, so history_length, "
                f"command_dim, the filter cutoff, the actuator gains and the camera must be the same in every phase"
            )


def _check_architecture(path: str, name: str, effective: dict[str, Any]) -> None:
    """A half-set architecture is a mistake: the two observation groups share one history window, and the two actuator
    groups share one nominal gain (the PD-gain randomisation scales a single value)."""
    hist = [k for k in _HISTORY_KEYS if k in effective]
    if hist and len(hist) != len(_HISTORY_KEYS):
        missing = [k for k in _HISTORY_KEYS if k not in effective]
        raise ProfileError(
            f"{path}: phase '{name}' sets {hist[0]} but not {missing[0]}; history_length must be set on both the "
            f"policy and the critic observation group"
        )
    for gain in _GAIN_FIELDS:
        keys = {g: f"env.scene.robot.actuators.{g}.{gain}" for g in _ACTUATOR_GROUPS}
        have = [g for g, k in keys.items() if k in effective]
        if have and len(have) != len(_ACTUATOR_GROUPS):
            missing = [g for g in _ACTUATOR_GROUPS if g not in have]
            raise ProfileError(
                f"{path}: phase '{name}' sets {gain} for {have[0]} but not {missing[0]}; set it on both actuator "
                f"groups ({' and '.join(_ACTUATOR_GROUPS)}) so the legs share one nominal gain"
            )


# ----------------------------------------------------------------------------------------------------------------
# Override flattening & value formatting
# ----------------------------------------------------------------------------------------------------------------

def _flatten_map(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested/pre-dotted override dict -> {dotted_key: raw_value}. Pre-dotted keys pass through unchanged."""
    out: dict[str, Any] = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten_map(v, key + "."))
        else:
            out[key] = v
    return out


def _format_value(v: Any) -> str:
    if isinstance(v, bool):  # before int: bool is an int subclass
        return "True" if v else "False"  # matches the repo's documented usage (env...debug_vis=False)
    if v is None:
        return "null"
    if isinstance(v, (int, float, str)):
        return str(v)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_format_value(x) for x in v) + "]"
    raise ProfileError(f"cannot format override value {v!r} (type {type(v).__name__})")


def flatten_overrides(d: dict[str, Any]) -> list[str]:
    """Nested/pre-dotted override dict -> sorted list of Hydra 'key=value' strings."""
    flat = _flatten_map(d)
    return sorted(f"{k}={_format_value(v)}" for k, v in flat.items())


# ----------------------------------------------------------------------------------------------------------------
# Command assembly
# ----------------------------------------------------------------------------------------------------------------

def effective_overrides(profile: TrainingProfile, phase_idx: int) -> dict[str, Any]:
    """The flat ``{dotted.key: value}`` overrides a phase runs with: the sensor file's values (depth profiles only), then
    the profile's global overrides, then the phase's own; later wins. Values are the raw YAML values."""
    merged = dict(profile.perception)
    merged.update(_flatten_map(profile.overrides))
    merged.update(_flatten_map(profile.phases[phase_idx].overrides))
    terrain = profile.phases[phase_idx].terrain or profile.terrain
    if terrain:
        merged["env.terrain_config"] = terrain
    return merged


def format_overrides(overrides: dict[str, Any]) -> list[str]:
    """Hydra ``key=value`` arguments, sorted by key."""
    return sorted(f"{k}={_format_value(v)}" for k, v in overrides.items())


def arch_overrides(profile: TrainingProfile, phase_idx: int) -> dict[str, Any]:
    """The subset of a phase's overrides that fixes the network input and the actuator model (observations, actuator
    gains, the pinned height command, the filter cutoff). These are what a checkpoint is tied to, and the only ones that
    also make sense for play / sim2sim, whose env configs disable the events and rewards a training run overrides.
    Training-time observation noise is excluded: those evaluations run noise-free (the PLAY config zeroes it)."""
    return {
        k: v
        for k, v in effective_overrides(profile, phase_idx).items()
        if k.startswith(_ARCH_PREFIXES) and not _ARCH_EXCLUDE_SEGMENTS.intersection(k.split("."))
    }


def phase_boundaries(profile: TrainingProfile) -> list[tuple[int, int]]:
    """Cumulative (start, end) iteration counts per phase: phase k resumes at the previous end."""
    out: list[tuple[int, int]] = []
    start = 0
    for p in profile.phases:
        end = start + p.iterations
        out.append((start, end))
        start = end
    return out


def build_batched_command(
    profile: TrainingProfile,
    phase_idx: int,
    cli_overrides: list[str] | None = None,
    cli_num_envs: int | None = None,
    cli_seed: int | None = None,
    cli_dashboard: bool | None = None,
    cli_viewer: bool | None = None,
    cli_dashboard_output: str | None = None,
    cli_headless: bool | None = None,
    cli_rendering_mode: str | None = None,
    cli_livestream: int | None = None,
    cli_probe_every: int | None = None,
) -> list[str]:
    """Assemble the train_batched.sh argv for one phase.

    CLI values (cli_*) beat per-phase beat global-profile. Trailing Hydra overrides from cli_overrides are
    appended LAST so Hydra's last-wins makes an explicit CLI override win over the phase's own value. ``cli_headless``
    is None to let the profile's ``headless`` decide (default headless), False to force the GUI.
    """
    phase = profile.phases[phase_idx]
    _, end = phase_boundaries(profile)[phase_idx]
    batch = phase.batch_iterations if phase.batched else phase.iterations
    num_envs = _first_not_none(cli_num_envs, phase.num_envs, profile.num_envs)
    seed = _first_not_none(cli_seed, phase.seed, profile.seed)

    phase_args = format_overrides(effective_overrides(profile, phase_idx))

    argv = [
        "bash", TRAIN_BATCHED,
        "--task", profile.task,
        "--experiment_name", profile.experiment_name,
        "--run_dir", profile.run_dir,
        "--total_iterations", str(end),
        "--batch_iterations", str(batch),
    ]
    if num_envs is not None:
        argv += ["--num_envs", str(num_envs)]
    if seed is not None:
        argv += ["--seed", str(seed)]
    if _first_not_none(cli_headless, profile.headless):
        argv += ["--headless"]
    else:
        argv += ["--gui"]
    rendering_mode = _first_not_none(cli_rendering_mode, profile.rendering_mode)
    if rendering_mode is not None:
        argv += ["--rendering_mode", str(rendering_mode)]
    livestream = _first_not_none(cli_livestream, profile.livestream)
    if livestream is not None:
        argv += ["--livestream", str(livestream)]
    if profile.max_fails is not None:
        argv += ["--max_fails", str(profile.max_fails)]
    probe_every = _first_not_none(cli_probe_every, profile.probe_every)
    if probe_every:  # None or 0 = off; train_batched.sh hands it on to train.py
        argv += [f"--probe_every={probe_every}"]
    if profile.warm_start:  # every phase: train.py applies it only to a fresh run and ignores it when it resumes
        argv += [f"--warm_start={profile.warm_start['checkpoint']}"]
        if profile.warm_start.get("difficulty_scale") is not None:
            argv += [f"--warm_start_difficulty={profile.warm_start['difficulty_scale']}"]
        if profile.warm_start.get("freeze_actor_iterations") is not None:
            argv += [f"--warm_start_freeze_iterations={profile.warm_start['freeze_actor_iterations']}"]
    # Live graphs: CLI > profile. train_batched.sh restarts the dashboard each batch; with it off there is nothing
    # for a viewer or an output path to do, so those flags are only emitted while the dashboard is on.
    dashboard = _first_not_none(cli_dashboard, profile.dashboard)
    viewer = _first_not_none(cli_viewer, profile.viewer)
    if not dashboard:
        argv += ["--no_dashboard"]
    else:
        argv += ["--dashboard_output", _first_not_none(cli_dashboard_output, profile.dashboard_output)]
        if not viewer:
            argv += ["--no_viewer"]
    argv += phase_args
    if cli_overrides:
        argv += list(cli_overrides)
    return argv


# ----------------------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------------------

def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _opt_int(path: str, field_name: str, v: Any) -> int | None:
    if v is None:
        return None
    if not _is_int(v):
        raise ProfileError(f"{path}: {field_name} must be an integer (got {v!r})")
    return int(v)


def _opt_bool(path: str, field_name: str, v: Any, default: bool) -> bool:
    if v is None:
        return default
    if not isinstance(v, bool):  # YAML true/false only: '1', 'yes_please' and quoted strings are mistakes
        raise ProfileError(f"{path}: {field_name} must be true or false (got {v!r})")
    return v


def _opt_positive_int(path: str, field_name: str, v: Any) -> int | None:
    if v is None:
        return None
    if not _is_int(v) or v < 1:
        raise ProfileError(f"{path}: {field_name} must be a positive integer (got {v!r})")
    return int(v)


def _parse_probe(path: str, block: Any) -> int | None:
    """The ``probe:`` block -> its ``every`` (None when the block is absent)."""
    if block is None:
        return None
    if not isinstance(block, dict) or set(block) != {"every"}:
        raise ProfileError(f"{path}: 'probe' must be a mapping with exactly one key, 'every' (e.g. probe: {{every: 25}})")
    return _opt_positive_int(path, "probe.every", block["every"])


_WARM_START_KEYS = {"checkpoint", "difficulty_scale", "freeze_actor_iterations"}
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _parse_warm_start(path: str, block: Any) -> dict[str, Any] | None:
    """The ``warm_start:`` block -> a checked dict (None when absent). The checkpoint must exist (relative paths: repo root)."""
    if block is None:
        return None
    if not isinstance(block, dict) or not block:
        raise ProfileError(f"{path}: 'warm_start' must be a mapping with a 'checkpoint' (e.g. warm_start: {{checkpoint: models/x/model_1.pt}})")
    unknown = set(block) - _WARM_START_KEYS
    if unknown:
        raise ProfileError(f"{path}: unknown warm_start key(s) {sorted(unknown)}; allowed {sorted(_WARM_START_KEYS)}")
    ckpt = block.get("checkpoint")
    if not isinstance(ckpt, str) or not ckpt:
        raise ProfileError(f"{path}: warm_start.checkpoint must be a file path (got {ckpt!r})")
    if not os.path.isfile(ckpt if os.path.isabs(ckpt) else os.path.join(REPO_ROOT, ckpt)):
        raise ProfileError(f"{path}: warm_start.checkpoint {ckpt!r} does not exist")
    out: dict[str, Any] = {"checkpoint": ckpt}
    scale = block.get("difficulty_scale")
    if scale is not None:
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not 0.0 <= scale <= 1.0:
            raise ProfileError(f"{path}: warm_start.difficulty_scale must be a number in [0, 1] (got {scale!r})")
        out["difficulty_scale"] = float(scale)
    out["freeze_actor_iterations"] = _opt_positive_int(path, "warm_start.freeze_actor_iterations", block.get("freeze_actor_iterations"))
    if out["freeze_actor_iterations"] is None:
        del out["freeze_actor_iterations"]
    return out


TERRAINS_DIR = os.path.join(REPO_ROOT, "src", "env", "quadruped_go2_locomotion", "terrains")
_TERRAIN_GRID_KEYS = ("size_m", "resolution_m", "rows", "columns")


def _parse_terrain(path: str, where: str, ref: Any) -> str | None:
    """A ``terrain:`` value -> the file's path (repo-relative when inside the repo). A bare name is ``terrains/<name>.yaml``."""
    if ref is None:
        return None
    if not isinstance(ref, str) or not ref:
        raise ProfileError(f"{path}: terrain of {where} must be a file name or path (got {ref!r})")
    bare = "/" not in ref and not ref.endswith((".yaml", ".yml"))
    full = os.path.join(TERRAINS_DIR, ref + ".yaml") if bare else (ref if os.path.isabs(ref) else os.path.join(REPO_ROOT, ref))
    if not os.path.isfile(full):
        raise ProfileError(f"{path}: terrain {ref!r} of {where} does not exist (looked for {full})")
    return os.path.relpath(full, REPO_ROOT) if full.startswith(REPO_ROOT + os.sep) else full


def _terrain_grid(file: str) -> dict[str, Any]:
    full = file if os.path.isabs(file) else os.path.join(REPO_ROOT, file)
    with open(full) as fh:
        tile = (yaml.safe_load(fh) or {}).get("tile") or {}
    defaults = {"size_m": 8.0, "resolution_m": 0.05, "rows": 10, "columns": 20}  # terrains/terrain_config.py defaults
    return {k: tile.get(k, defaults[k]) for k in _TERRAIN_GRID_KEYS}


def _check_terrains(path: str, profile: TrainingProfile) -> None:
    """A phase's terrain needs a Rough task, must not be set twice, and every phase must use the same tile grid: the
    terrain level of each env is saved with the checkpoint and resumed by the next phase."""
    files = [p.terrain or profile.terrain for p in profile.phases]
    if not any(files):
        return
    if "Rough" not in profile.task:
        raise ProfileError(f"{path}: `terrain:` needs a Rough task (the flat task has no terrain mix); task is {profile.task!r}")
    for idx, phase in enumerate(profile.phases):
        if "env.terrain_config" in _flatten_map(profile.overrides) or "env.terrain_config" in _flatten_map(phase.overrides):
            raise ProfileError(f"{path}: set the terrain with `terrain:`, not with an env.terrain_config override (phase '{phase.name}')")
    default = os.path.join(TERRAINS_DIR, "terrain.yaml")  # a phase without its own terrain trains on the env default
    grids = {idx: _terrain_grid(f or default) for idx, f in enumerate(files)}
    first_idx = next(iter(grids))
    for idx, grid in grids.items():
        for key in _TERRAIN_GRID_KEYS:
            if grid[key] != grids[first_idx][key]:
                raise ProfileError(
                    f"{path}: phase '{profile.phases[idx].name}' terrain has tile.{key}={grid[key]} but phase "
                    f"'{profile.phases[first_idx].name}' has {grids[first_idx][key]}; the grid (rows, columns, size_m, resolution_m) "
                    f"must be the same in every phase because the terrain levels are resumed across phases"
                )


def _opt_choice(path: str, field_name: str, v: Any, choices: tuple) -> Any:
    if v is None:
        return None
    if v not in choices or isinstance(v, bool):
        raise ProfileError(f"{path}: {field_name} must be one of {list(choices)} (got {v!r})")
    return v


def _opt_str(path: str, field_name: str, v: Any, default: str) -> str:
    if v is None:
        return default
    if not isinstance(v, str) or not v:
        raise ProfileError(f"{path}: {field_name} must be a non-empty string (got {v!r})")
    return v


def _first_not_none(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return None


def resolve_profile_path(profile: str) -> str:
    """A path ending in .yaml is used as-is; otherwise look up src/training/profiles/<name>.yaml at the repo root."""
    if profile.endswith((".yaml", ".yml")):
        return profile
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "profiles", f"{profile}.yaml")


# ----------------------------------------------------------------------------------------------------------------
# CLI orchestrator
# ----------------------------------------------------------------------------------------------------------------

def parse_cli(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the orchestrator's CLI. Unset live-graph flags are None so the profile decides (CLI > profile)."""
    parser = argparse.ArgumentParser(
        description="Run a phased training profile by chaining src/training/train_batched.sh invocations.",
    )
    parser.add_argument("--profile", required=True, help="Profile name (src/training/profiles/<name>.yaml) or a path.")
    parser.add_argument("--dry_run", action="store_true", help="Print the resolved per-phase commands; launch nothing.")
    parser.add_argument("--print_overrides", action="store_true",
                        help="Print one phase's Hydra overrides on a single line (nothing else) for other tools, e.g. "
                             "play.py / run_sim2sim_eval.sh, then exit. Phase: --phase (default the last).")
    parser.add_argument("--phase", type=int, default=None, help="With --print_overrides: 1-based phase (default: last).")
    parser.add_argument("--print_task", action="store_true", help="Print the profile's gym task id, then exit.")
    parser.add_argument("--sensor", default=None,
                        help="Depth profiles: use this camera instead of perception.sensor (a name from src/common/sensors/ "
                             "or a .yaml path).")
    parser.add_argument("--depth_backend", choices=DEPTH_BACKENDS, default=None,
                        help="Depth profiles: render depth with this backend instead of perception.backend.")
    parser.add_argument("--arch_only", action="store_true",
                        help="With --print_overrides: only the architecture subset (observations, actuator gains, pinned "
                             "height), which is all play / sim2sim can apply (their configs disable the events/rewards).")
    parser.add_argument("--start_phase", type=int, default=1, help="1-based phase to start at (resume a run).")
    parser.add_argument("--only_phase", type=int, default=None, help="1-based phase to run alone.")
    parser.add_argument("--num_phases", type=int, default=None,
                        help="Run only the first K phases of the profile (1 <= K <= the profile's num_phases), e.g. "
                             "--num_phases 1 to run just the first phase. Later phases are not run.")
    parser.add_argument("--num_envs", type=int, default=None, help="Override num_envs for all phases.")
    parser.add_argument("--seed", type=int, default=None, help="Override seed for all phases.")
    # Explicit underscore pairs (BooleanOptionalAction would emit --no-dashboard, the repo uses --no_dashboard).
    parser.add_argument("--dashboard", dest="dashboard", action="store_true", default=None,
                        help="Force the live dashboard ON, overriding the profile's `dashboard`.")
    parser.add_argument("--no_dashboard", dest="dashboard", action="store_false",
                        help="Force the live dashboard OFF, overriding the profile's `dashboard`.")
    parser.add_argument("--viewer", dest="viewer", action="store_true", default=None,
                        help="Force the feh viewer ON, overriding the profile's `viewer`.")
    parser.add_argument("--no_viewer", dest="viewer", action="store_false",
                        help="Force the feh viewer OFF, overriding the profile's `viewer`.")
    parser.add_argument("--dashboard_output", type=str, default=None, help="Override the profile's dashboard PNG path.")
    parser.add_argument("--rendering_mode", choices=RENDERING_MODES, default=None,
                        help="Isaac Sim rendering mode; overrides the profile's `rendering_mode`.")
    parser.add_argument("--probe_every", type=int, default=None,
                        help="Record the network probe every N iterations (0 = off); overrides the profile's `probe`.")
    parser.add_argument("--livestream", type=int, choices=LIVESTREAM_MODES, default=None,
                        help="Isaac Sim livestream (1 or 2); overrides the profile's `livestream`.")
    parser.add_argument("--gui", action="store_true",
                        help="Run with the Isaac Sim GUI (omit the default --headless). Heavy -- meant for WATCHING "
                             "with a small --num_envs, not a full-throughput run; the window relaunches each "
                             "batch (every batch_iterations). Needs the container's X11 passthrough (docker-compose.yml).")
    parser.add_argument(
        "overrides", nargs="*",
        help="Trailing Hydra key=value overrides applied to EVERY phase (win over the profile's own values).",
    )
    args = parser.parse_args(argv)
    args._parser = parser  # so main() can report a bad --start_phase/--only_phase through argparse
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_cli(argv)
    parser = args._parser
    path = resolve_profile_path(args.profile)
    profile = load_profile(path, sensor=args.sensor, depth_backend=args.depth_backend)
    if not profile.perception:
        for override in args.overrides:
            _refuse_depth_override(path, override.lstrip("+~"))
    if args.print_task:
        print(profile.task)
        return 0
    n = profile.num_phases
    if args.print_overrides:
        idx = (args.phase - 1) if args.phase is not None else n - 1
        if not 0 <= idx < n:
            parser.error(f"--phase must be between 1 and the profile's num_phases ({n}), got {args.phase}")
        chosen = arch_overrides(profile, idx) if args.arch_only else effective_overrides(profile, idx)
        print(" ".join(format_overrides(chosen)))
        return 0
    if args.num_phases is not None:
        if not 1 <= args.num_phases <= n:
            parser.error(f"--num_phases must be between 1 and the profile's num_phases ({n}), got {args.num_phases}")
        n = args.num_phases
    if args.only_phase is not None:
        indices = [args.only_phase - 1]
    else:
        indices = list(range(args.start_phase - 1, n))
        if not indices:
            parser.error(f"--start_phase {args.start_phase} is beyond the last phase ({n}): nothing would run")
    for i in indices:
        if not 0 <= i < n:
            parser.error(f"phase index {i + 1} out of range 1..{n}")

    for i in indices:
        cmd = build_batched_command(
            profile, i, cli_overrides=args.overrides or None, cli_num_envs=args.num_envs, cli_seed=args.seed,
            cli_dashboard=args.dashboard, cli_viewer=args.viewer, cli_dashboard_output=args.dashboard_output,
            cli_headless=False if args.gui else None,
            cli_rendering_mode=args.rendering_mode, cli_livestream=args.livestream,
            cli_probe_every=args.probe_every,
        )
        print(f"\n=== phase {i + 1}/{n}: {profile.phases[i].name} ===")
        print(" ".join(cmd))
        if args.dry_run:
            continue
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        result = subprocess.run(cmd, cwd=repo_root)
        if result.returncode != 0:
            print(f"[train_profile] phase '{profile.phases[i].name}' exited {result.returncode}; stopping.")
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
