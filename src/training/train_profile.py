# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
@brief Declarative, phased training profiles for the Go2 locomotion task.

@details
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

# ----------------------------------------------------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------------------------------------------------

DEFAULT_TASK = "Quadruped-Locomotion-Go2"
TRAIN_BATCHED = "src/training/train_batched.sh"

_PHASE_KEYS = {"name", "iterations", "batched", "batch_iterations", "num_envs", "seed", "overrides"}
_TOPLEVEL_KEYS = {
    "experiment_name", "run_dir", "task", "num_envs", "seed", "dashboard", "viewer", "dashboard_output",
    "headless", "rendering_mode", "livestream", "max_fails",
    "overrides", "num_phases", "phases",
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
)
# Training-time randomisation that also sits under env.observations: NOT architecture. play / sim2sim evaluate without
# observation noise (the PLAY config zeroes it), so forwarding it would switch it back on.
_ARCH_EXCLUDE_SEGMENTS = {"noise_amp", "noise"}
_HISTORY_KEYS = ("env.observations.policy.history_length", "env.observations.critic.history_length")
_ACTUATOR_GROUPS = ("hip_thigh", "calves")
_GAIN_FIELDS = ("stiffness", "damping")


class ProfileError(ValueError):
    """
    @brief A training profile is malformed or targets an out-of-scope field.
    """


@dataclass
class Phase:
    """
    @brief One training phase: how many iterations it runs, how it is batched and its overrides.

    @details batch_iterations is set only when batched is true. num_envs and seed are None to inherit from the
    profile. overrides is a nested or pre-dotted Hydra override map applied on top of the profile's.
    """

    name: str
    iterations: int
    batched: bool = False
    batch_iterations: int | None = None
    num_envs: int | None = None
    seed: int | None = None
    overrides: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainingProfile:
    """
    @brief A whole training recipe: experiment and run folder, launch options and the ordered phases.
    """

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
    overrides: dict[str, Any] = field(default_factory=dict)  # applied to every phase (phase wins on conflict)


# ----------------------------------------------------------------------------------------------------------------
# Loading & validation
# ----------------------------------------------------------------------------------------------------------------

def load_profile(path: str) -> TrainingProfile:
    """
    @brief Parse and validate a training-profile YAML file.

    @param path Profile YAML file.
    @return The validated TrainingProfile.
    @throws ProfileError Unknown keys, missing required fields, num_phases not matching the phases list, a bad field
    value, or an override outside env/agent or on a baked-in constant.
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

    profile = TrainingProfile(
        experiment_name=str(raw["experiment_name"]),
        run_dir=str(raw["run_dir"]),
        task=str(raw.get("task", DEFAULT_TASK)),
        num_envs=_opt_int(path, "num_envs", raw.get("num_envs")),
        seed=_opt_int(path, "seed", raw.get("seed")),
        dashboard=_opt_bool(path, "dashboard", raw.get("dashboard"), True),
        viewer=_opt_bool(path, "viewer", raw.get("viewer"), True),
        dashboard_output=_opt_str(path, "dashboard_output", raw.get("dashboard_output"), DEFAULT_DASHBOARD_OUTPUT),
        headless=_opt_bool(path, "headless", raw.get("headless"), True),
        rendering_mode=_opt_choice(path, "rendering_mode", raw.get("rendering_mode"), RENDERING_MODES),
        livestream=_opt_choice(path, "livestream", raw.get("livestream"), LIVESTREAM_MODES),
        max_fails=_opt_positive_int(path, "max_fails", raw.get("max_fails")),
        overrides=raw.get("overrides") or {},
        num_phases=int(num_phases),
        phases=phases,
    )
    # validate every override path (global + per-phase)
    for src, ov in [("<global>", profile.overrides)] + [(p.name, p.overrides) for p in profile.phases]:
        for dotted in _flatten_map(ov):
            _check_override_path(path, src, dotted)
    for i, phase in enumerate(profile.phases):
        _check_architecture(path, phase.name, effective_overrides(profile, i))
    _check_architecture_is_constant(path, profile)
    return profile


def _parse_phase(path: str, idx: int, rp: Any, seen_names: set[str]) -> Phase:
    """
    @brief Validate one entry of the phases list and build its Phase.

    @param path Profile file path, used in error messages.
    @param idx 0-based position of the phase in the list.
    @param rp Raw phase mapping from the YAML.
    @param seen_names Names of earlier phases; this phase's name is added. Duplicates are rejected.
    @return The parsed Phase.
    @throws ProfileError The entry is malformed (see the message).
    """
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
    )


def _check_override_path(path: str, src: str, dotted: str) -> None:
    """
    @brief Reject an override that Hydra cannot reach or that targets a baked-in constant.

    @param path Profile file path, used in error messages.
    @param src Phase name, or `<global>` for the profile-level overrides; used in error messages.
    @param dotted Dotted override key, e.g. env.rewards.stand_still.weight.
    @throws ProfileError The head is not env/agent, or a segment is in _BAKED_IN_SEGMENTS.
    """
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


def _check_architecture_is_constant(path: str, profile: TrainingProfile) -> None:
    """
    @brief Require every phase to have the same network input and actuator model as the first.

    @details Phases chain by resume from the previous phase's checkpoint, so one that differs would load weights of the wrong
    shape or train at other gains.

    @param path Profile file path, used in error messages.
    @param profile The loaded profile.
    @throws ProfileError A later phase changes an architecture override.
    """
    first = arch_overrides(profile, 0)
    for i in range(1, len(profile.phases)):
        arch = arch_overrides(profile, i)
        if arch != first:
            diff = sorted(k for k in set(first) | set(arch) if first.get(k) != arch.get(k))
            raise ProfileError(
                f"{path}: phase '{profile.phases[i].name}' changes the architecture from phase "
                f"'{profile.phases[0].name}': {diff}. Phases resume from each other's checkpoint, so history_length, "
                f"command_dim, the filter cutoff and the actuator gains must be the same in every phase"
            )


def _check_architecture(path: str, name: str, effective: dict[str, Any]) -> None:
    """
    @brief Reject a half-set architecture.

    @details The two observation groups share one history window, and the two actuator groups share one nominal gain (the
    PD-gain randomisation scales a single value).

    @param path Profile file path, used in error messages.
    @param name Phase name, used in error messages.
    @param effective The phase's flat overrides from effective_overrides.
    @throws ProfileError history_length is set on one observation group only, or a gain on one actuator group only.
    """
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
    """
    @brief Flatten a nested or pre-dotted override map into dotted keys.

    @details Pre-dotted keys pass through unchanged.

    @param d Override map (may be None or empty).
    @param prefix Key prefix used while recursing.
    @return {dotted_key: raw_value}.
    """
    out: dict[str, Any] = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten_map(v, key + "."))
        else:
            out[key] = v
    return out


def _format_value(v: Any) -> str:
    """
    @brief Render one override value as Hydra command-line text.

    @details Booleans become True/False, None becomes null, lists become [a,b,...].

    @param v Value from the YAML.
    @return The value as Hydra text.
    @throws ProfileError The value is of an unsupported type (e.g. a nested mapping inside a list).
    """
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
    """
    @brief Nested/pre-dotted override dict -> sorted list of Hydra 'key=value' strings.

    @param d Override map, nested or pre-dotted.
    @return Sorted Hydra key=value strings.
    """
    flat = _flatten_map(d)
    return sorted(f"{k}={_format_value(v)}" for k, v in flat.items())


# ----------------------------------------------------------------------------------------------------------------
# Command assembly
# ----------------------------------------------------------------------------------------------------------------

def effective_overrides(profile: TrainingProfile, phase_idx: int) -> dict[str, Any]:
    """
    @brief The flat ``{dotted.key: value}`` overrides a phase runs with.

    @details The profile's global overrides, then the phase's own (the phase wins). Values are the raw YAML values.

    @param profile Loaded training profile.
    @param phase_idx 0-based index of the phase.
    @return The merged overrides.
    """
    merged = _flatten_map(profile.overrides)
    merged.update(_flatten_map(profile.phases[phase_idx].overrides))
    return merged


def format_overrides(overrides: dict[str, Any]) -> list[str]:
    """
    @brief Hydra ``key=value`` arguments, sorted by key.

    @param overrides Flat overrides from effective_overrides.
    @return Sorted key=value strings.
    """
    return sorted(f"{k}={_format_value(v)}" for k, v in overrides.items())


def arch_overrides(profile: TrainingProfile, phase_idx: int) -> dict[str, Any]:
    """
    @brief The subset of a phase's overrides that fixes the network input and the actuator model.

    @details Observations, actuator gains, the pinned height command and the filter cutoff. These are what a checkpoint is
    tied to, and the only ones that also make sense for play / sim2sim, whose env configs disable the events and rewards a
    training run overrides. Training-time observation noise is excluded: those evaluations run noise-free (the PLAY config
    zeroes it).

    @param profile Loaded training profile.
    @param phase_idx 0-based index of the phase.
    @return The architecture overrides, flat.
    """
    return {
        k: v
        for k, v in effective_overrides(profile, phase_idx).items()
        if k.startswith(_ARCH_PREFIXES) and not _ARCH_EXCLUDE_SEGMENTS.intersection(k.split("."))
    }


def phase_boundaries(profile: TrainingProfile) -> list[tuple[int, int]]:
    """
    @brief Cumulative (start, end) iteration counts per phase: phase k resumes at the previous end.

    @param profile Loaded training profile.
    @return [(start, end)] cumulative iteration counts, one per phase.
    """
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
) -> list[str]:
    """
    @brief Assemble the train_batched.sh argv for one phase.

    @details CLI values (cli_*) beat per-phase beat global-profile. Trailing Hydra overrides from cli_overrides are
    appended LAST so Hydra's last-wins makes an explicit CLI override win over the phase's own value. ``cli_headless``
    is None to let the profile's ``headless`` decide (default headless), False to force the GUI.

    @param profile Loaded training profile.
    @param phase_idx 0-based index of the phase to run.
    @param cli_overrides Hydra key=value overrides from the command line, appended last; None for none.
    @param cli_num_envs --num_envs from the command line; None to use the phase or profile value.
    @param cli_seed --seed from the command line; None to use the phase or profile value.
    @param cli_dashboard Force the live dashboard on or off; None to use the profile value.
    @param cli_viewer Force the feh viewer on or off; None to use the profile value.
    @param cli_dashboard_output Dashboard PNG path; None to use the profile value.
    @param cli_headless None to let the profile decide, False to force the GUI.
    @param cli_rendering_mode Isaac Sim rendering mode; None to use the profile value.
    @param cli_livestream Isaac Sim livestream mode (1 or 2); None to use the profile value.
    @return argv list for subprocess.run, starting with bash src/training/train_batched.sh.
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
    """
    @brief True for a real int; bool is rejected even though it subclasses int.

    @param v Value to test.
    @return Whether v is an int and not a bool.
    """
    return isinstance(v, int) and not isinstance(v, bool)


def _opt_int(path: str, field_name: str, v: Any) -> int | None:
    """
    @brief Validate an optional integer field.

    @param path Profile file path, used in error messages.
    @param field_name Field name, used in error messages.
    @param v Raw value read from the YAML; None when the key is absent.
    @return The integer, or None when absent.
    @throws ProfileError v is present but not an integer.
    """
    if v is None:
        return None
    if not _is_int(v):
        raise ProfileError(f"{path}: {field_name} must be an integer (got {v!r})")
    return int(v)


def _opt_bool(path: str, field_name: str, v: Any, default: bool) -> bool:
    """
    @brief Validate an optional YAML boolean field.

    @details Only YAML true/false is accepted; strings such as 'yes' are treated as mistakes.

    @param path Profile file path, used in error messages.
    @param field_name Field name, used in error messages.
    @param v Raw value read from the YAML; None when the key is absent.
    @param default Value used when the key is absent.
    @return The boolean, or default when absent.
    @throws ProfileError v is present but not a boolean.
    """
    if v is None:
        return default
    if not isinstance(v, bool):  # YAML true/false only: '1', 'yes_please' and quoted strings are mistakes
        raise ProfileError(f"{path}: {field_name} must be true or false (got {v!r})")
    return v


def _opt_positive_int(path: str, field_name: str, v: Any) -> int | None:
    """
    @brief Validate an optional integer field that must be at least 1.

    @param path Profile file path, used in error messages.
    @param field_name Field name, used in error messages.
    @param v Raw value read from the YAML; None when the key is absent.
    @return The integer, or None when absent.
    @throws ProfileError v is present but not a positive integer.
    """
    if v is None:
        return None
    if not _is_int(v) or v < 1:
        raise ProfileError(f"{path}: {field_name} must be a positive integer (got {v!r})")
    return int(v)


def _opt_choice(path: str, field_name: str, v: Any, choices: tuple) -> Any:
    """
    @brief Validate an optional field against a fixed set of choices.

    @param path Profile file path, used in error messages.
    @param field_name Field name, used in error messages.
    @param v Raw value read from the YAML; None when the key is absent.
    @param choices Allowed values.
    @return The value, or None when absent.
    @throws ProfileError v is present but not one of choices (booleans never match).
    """
    if v is None:
        return None
    if v not in choices or isinstance(v, bool):
        raise ProfileError(f"{path}: {field_name} must be one of {list(choices)} (got {v!r})")
    return v


def _opt_str(path: str, field_name: str, v: Any, default: str) -> str:
    """
    @brief Validate an optional non-empty string field.

    @param path Profile file path, used in error messages.
    @param field_name Field name, used in error messages.
    @param v Raw value read from the YAML; None when the key is absent.
    @param default Value used when the key is absent.
    @return The string, or default when absent.
    @throws ProfileError v is present but not a non-empty string.
    """
    if v is None:
        return default
    if not isinstance(v, str) or not v:
        raise ProfileError(f"{path}: {field_name} must be a non-empty string (got {v!r})")
    return v


def _first_not_none(*vals: Any) -> Any:
    """
    @brief The first argument that is not None (CLI over phase over profile precedence).

    @param vals Candidates in priority order.
    @return The first non-None value, or None when all are None.
    """
    for v in vals:
        if v is not None:
            return v
    return None


def resolve_profile_path(profile: str) -> str:
    """
    @brief A path ending in .yaml is used as-is; otherwise look up `src/training/profiles/<name>.yaml` at the repo root.

    @param profile Profile name (obs_stacking_with_height) or a .yaml/.yml path.
    @return Path of the profile file (not checked for existence).
    """
    if profile.endswith((".yaml", ".yml")):
        return profile
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "profiles", f"{profile}.yaml")


# ----------------------------------------------------------------------------------------------------------------
# CLI orchestrator
# ----------------------------------------------------------------------------------------------------------------

def parse_cli(argv: list[str] | None = None) -> argparse.Namespace:
    """
    @brief Parse the orchestrator's CLI. Unset live-graph flags are None so the profile decides (CLI > profile).

    @param argv Arguments to parse; None reads sys.argv.
    @return Parsed namespace; its _parser attribute holds the parser for later error reporting.
    """
    parser = argparse.ArgumentParser(
        description="Run a phased training profile by chaining src/training/train_batched.sh invocations.",
    )
    parser.add_argument("--profile", required=True, help="Profile name (src/training/profiles/<name>.yaml) or a path.")
    parser.add_argument("--dry_run", action="store_true", help="Print the resolved per-phase commands; launch nothing.")
    parser.add_argument("--print_overrides", action="store_true",
                        help="Print one phase's Hydra overrides on a single line (nothing else) for other tools, e.g. "
                             "play.py / run_sim2sim_eval.sh, then exit. Phase: --phase (default the last).")
    parser.add_argument("--phase", type=int, default=None, help="With --print_overrides: 1-based phase (default: last).")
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
    """
    @brief CLI entry point: run the selected phases of a profile one after another.

    @details Each phase is a train_batched.sh run that resumes from the previous phase's final checkpoint in
    the same run folder. With --dry_run the commands are only printed.

    @param argv Arguments to parse; None reads sys.argv.
    @return 0 on success, otherwise the exit code of the first phase that failed.
    """
    args = parse_cli(argv)
    parser = args._parser
    profile = load_profile(resolve_profile_path(args.profile))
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
