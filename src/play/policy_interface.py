# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
@brief Rebuild the policy's input layer in play / eval from the settings saved with the model.

@details
Training writes ``<run>/params/env.yaml`` next to every checkpoint. It records which observation terms the policy was
trained on and in what order, how many frames were stacked, how wide the command was, how joint velocity was filtered
and which joint gains the actuators had. Without it, play / eval build the environment from today's ``env_cfg.py`` and
a model trained with another layout cannot even be loaded.

Only the policy's interface is restored. Terrain, noise, action delay, pushes and the other play settings stay as they
are. The Isaac Lab objects to edit are passed in, so the tests need no simulator.

play.py and eval import this module BEFORE Isaac Sim starts, so only the standard library is imported at the top. yaml
and torch are imported inside the functions that use them, which all run after the app is up.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass

# Observation terms that can be rebuilt: name -> (width in one frame, functions a saved record may name for it).
# A term or function that is not listed here is refused rather than guessed. The command's width comes from the record.
_TERMS = {
    "base_lin_vel": (3, {"base_lin_vel", "logged_base_lin_vel"}),
    "base_ang_vel": (3, {"base_ang_vel", "logged_base_ang_vel"}),
    "projected_gravity": (3, {"projected_gravity", "logged_projected_gravity"}),
    "velocity_commands": (None, {"generated_commands", "logged_generated_commands", "commands_obs"}),
    "joint_pos": (12, {"joint_pos_rel", "logged_joint_pos_rel"}),
    "joint_vel": (12, {"joint_vel_rel", "logged_joint_vel_rel", "JointVelFiltered"}),
    "actions": (12, {"last_action", "logged_last_action"}),
}
_GROUP_SETTINGS = ("concatenate_terms", "concatenate_dim", "enable_corruption", "history_length",
                   "flatten_history_dim")
_ACTUATOR_LIMITS = ("effort_limit", "saturation_effort", "velocity_limit", "velocity_limit_sim")
_FULL_COMMAND = 6  # [lin_x, lin_y, ang_z, pitch, lean, height]; earlier models take the first five


class UnsupportedModel(RuntimeError):
    """
    @brief The current environment cannot reproduce what this model was trained on.
    """


@dataclass(frozen=True)
class Term:
    """
    @brief One saved observation term: name, function, parameters, clip and scale.

    @details func is the function name without its module, because the module path has moved between
    repository layouts.
    """

    name: str
    func: str  # function name without its module: the module path has moved between repository layouts
    params: dict
    clip: tuple | None
    scale: object


@dataclass(frozen=True)
class Group:
    """
    @brief One saved observation group: its terms in order and its history length (None for one frame).
    """

    terms: tuple[Term, ...]
    history_length: int | None  # None: single frame

    def term(self, name: str) -> Term | None:
        """
        @brief Look up a term of this group by name.

        @param name Observation term name, e.g. joint_vel.
        @return The Term, or None when the group has no such term.
        """
        return next((t for t in self.terms if t.name == name), None)


@dataclass(frozen=True)
class PolicyInterface:
    """
    @brief What one model was trained with, as far as play / eval need it.
    """

    policy: Group
    critic: Group | None  # None: the critic read the policy's observations
    command_width: int
    actuators: dict
    action_scale: float
    default_joint_pos: dict
    control_dt: float
    problems: tuple[str, ...]  # reasons the observations cannot be rebuilt

    def frame_width(self, group: Group) -> int:
        """
        @brief Width of one observation frame of a group.

        @details Each term's width comes from _TERMS; the command term's width is command_width.

        @param group Saved observation group.
        @return Number of values in one frame.
        """
        widths = (_TERMS.get(t.name, (0, None))[0] for t in group.terms)
        return sum(self.command_width if w is None else w for w in widths)

    def input_dim(self, group: Group) -> int:
        """
        @brief Network input size for a group: frame width times history length.

        @param group Saved observation group.
        @return Number of input values.
        """
        return self.frame_width(group) * (group.history_length or 1)

    @property
    def actor_dim(self) -> int:
        """
        @brief Actor input size.

        @return Number of actor inputs.
        """
        return self.input_dim(self.policy)

    @property
    def critic_dim(self) -> int:
        """
        @brief Critic input size (the policy group's when the critic had no group of its own).

        @return Number of critic inputs.
        """
        return self.input_dim(self.critic or self.policy)

    @property
    def joint_vel_cutoff_hz(self) -> float | None:
        """
        @brief Cutoff of the joint_vel low-pass filter the model was trained with.

        @return Cutoff in Hz, or None when joint_vel is not a JointVelFiltered term.
        """
        term = self.policy.term("joint_vel")
        return term.params.get("cutoff_hz") if term and term.func == "JointVelFiltered" else None

    def gains(self, attribute: str) -> list[float]:
        """
        @brief The distinct ``stiffness`` or ``damping`` values over the actuator groups.

        @param attribute stiffness or damping.
        @return Sorted distinct values.
        """
        return sorted({float(a[attribute]) for a in self.actuators.values()})

    def describe(self) -> str:
        """
        @brief One printable summary of the model's inputs, command width, filter and gains.

        @return Two-line text for the [INFO] Model inputs log line.
        """
        frames = self.policy.history_length or 1
        gains = "/".join(",".join(f"{v:g}" for v in self.gains(a)) for a in ("stiffness", "damping"))
        cutoff = self.joint_vel_cutoff_hz
        return (
            f"{frames} frame(s) x {self.frame_width(self.policy)} = {self.actor_dim} actor / {self.critic_dim} critic"
            f" inputs, command {self.command_width} values, joint_vel filter {f'{cutoff:g} Hz' if cutoff else 'off'},"
            f" kp/kd {gains}\n         per frame: {', '.join(t.name for t in self.policy.terms)}"
        )


# ----------------------------------------------------------------------------------------------------------------------
# Reading the record
# ----------------------------------------------------------------------------------------------------------------------


def record_path(checkpoint: str) -> str:
    """
    @brief Path of the params/env.yaml that belongs to a checkpoint.

    @param checkpoint Checkpoint file (`model_<N>.pt`); its run folder holds params/env.yaml.
    @return Path of params/env.yaml in the checkpoint's run folder (not checked for existence).
    """
    return os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "params", "env.yaml")


def _tuple(value):
    """
    @brief Turn a YAML list into a tuple; any other value is returned unchanged.

    @param value Value from the record.
    @return A tuple for a list, otherwise value.
    """
    return tuple(value) if isinstance(value, list) else value


def _parse_group(name: str, raw: dict, problems: list[str]) -> Group:
    """
    @brief Build a Group from one observation group of the record.

    @details Terms that no longer exist or use an unknown function are still parsed, and the reason is
    appended to problems.

    @param name Group name (policy or critic), used in problem messages.
    @param raw The group's mapping from params/env.yaml.
    @param problems List the reasons the group cannot be rebuilt are appended to.
    @return The parsed Group.
    """
    terms = []
    for term_name, term in raw.items():
        if term_name in _GROUP_SETTINGS or not isinstance(term, dict):
            continue
        func = str(term["func"]).split(":")[-1]
        if term_name not in _TERMS:
            problems.append(f"{name} observation '{term_name}' no longer exists")
        elif func not in _TERMS[term_name][1]:
            problems.append(f"{name} observation '{term_name}' uses the unknown function '{func}'")
        terms.append(Term(term_name, func, dict(term.get("params") or {}), _tuple(term.get("clip")),
                          _tuple(term.get("scale"))))
    return Group(tuple(terms), raw.get("history_length") or None)


def _read_record(stream) -> dict:
    """
    @brief Reads Isaac Lab's config dumps: ``!!python/*`` tags become plain lists, mappings and strings. Runs no code.

    @param stream Open text stream of params/env.yaml.
    @return The record as plain dicts, lists and scalars.
    """
    import yaml

    class RecordLoader(yaml.SafeLoader):
        """
        @brief SafeLoader subclass that receives the python/* tag constructor.
        """

        pass

    def plain(loader, _suffix, node):
        """
        @brief Construct a python/* tagged node as the plain YAML value it wraps.

        @param loader The loader in use.
        @param _suffix Tag suffix after python/ (unused).
        @param node Tagged YAML node.
        @return A list, dict or string.
        """
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        return loader.construct_scalar(node)

    RecordLoader.add_multi_constructor("tag:yaml.org,2002:python/", plain)
    return yaml.load(stream, Loader=RecordLoader)  # noqa: S506 (SafeLoader subclass)


def _command_width(policy: Group, ranges: dict) -> int:
    """
    @brief How many command values the policy reads.

    @details Its recorded ``command_dim``, or for runs from before that setting existed, whether a height command was
    configured.

    @param policy The saved policy observation group.
    @param ranges The recorded base_velocity command ranges.
    @return The command width, 5 or 6.
    """
    term = policy.term("velocity_commands")
    if term is not None and "command_dim" in term.params:
        return int(term.params["command_dim"])
    return _FULL_COMMAND if ranges.get("height") is not None else _FULL_COMMAND - 1


def load_interface(checkpoint: str) -> PolicyInterface | None:
    """
    @brief The interface recorded beside ``checkpoint``, or None when it has no ``params/env.yaml``.

    @param checkpoint Checkpoint file (`model_<N>.pt`); its run folder holds params/env.yaml.
    @return The model's PolicyInterface, or None.
    @throws UnsupportedModel params/env.yaml exists but cannot be read.
    """
    import yaml

    path = record_path(checkpoint)
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            record = _read_record(f)
        problems: list[str] = []
        observations = record["observations"]
        policy = _parse_group("policy", observations["policy"], problems)
        critic = _parse_group("critic", observations["critic"], problems) if observations.get("critic") else None
        ranges = record["commands"]["base_velocity"]["ranges"]
        if ranges.get("lin_pos_z") is not None:
            problems.append("the old height command 'lin_pos_z' no longer exists")
        robot = record["scene"]["robot"]
        return PolicyInterface(
            policy=policy,
            critic=critic,
            command_width=_command_width(policy, ranges),
            actuators=robot["actuators"],
            action_scale=record["actions"]["joint_pos"]["scale"],
            default_joint_pos=robot["init_state"]["joint_pos"],
            control_dt=record["sim"]["dt"] * record["decimation"],
            problems=tuple(problems),
        )
    except (yaml.YAMLError, KeyError, TypeError) as e:
        reason = " ".join(f"{type(e).__name__}: {e}".split())
        raise UnsupportedModel(f"cannot read the saved settings in {path} ({reason})") from e


# ----------------------------------------------------------------------------------------------------------------------
# Applying it to the environment config
# ----------------------------------------------------------------------------------------------------------------------


def override_keys(hydra_args: list[str]) -> set[str]:
    """
    @brief The config paths the user set on the command line (``env.x=1``, ``+agent.y=2``, ``~env.z``).

    @param hydra_args Hydra arguments left after argparse.
    @return Set of dotted config paths, without the + and ~ prefixes.
    """
    return {
        arg.split("=", 1)[0].lstrip("+~")
        for arg in hydra_args
        if not arg.startswith("-") and ("=" in arg or arg.startswith("~"))
    }


def _overridden(path: str, keys) -> bool:
    """
    @brief True when a config path, one of its parents or one of its children was set on the command line.

    @param path Dotted config path.
    @param keys Paths from override_keys.
    @return Whether the path is covered by an override.
    """
    return any(path == k or path.startswith(k + ".") or k.startswith(path + ".") for k in keys)


def _same(a, b) -> bool:
    """
    @brief Deep equality for config values: lists and tuples compare alike, numbers with math.isclose.

    @param a First value.
    @param b Second value.
    @return Whether the values match.
    """
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b)):
        return math.isclose(a, b)
    return a == b


def _robot_problems(interface: PolicyInterface, env_cfg) -> list[str]:
    """
    @brief Differences in the robot itself. Those are refused: play must not quietly change the physics.

    @param interface Interface read from the model's params/env.yaml.
    @param env_cfg Environment config of the current task.
    @return Printable problems; empty when the robot matches.
    """
    robot = env_cfg.scene.robot
    saved, current = interface.actuators, robot.actuators
    problems = []
    if set(saved) != set(current):
        problems.append(f"it used actuator groups {sorted(saved)}, this robot has {sorted(current)}")
    else:
        for name, actuator in current.items():
            for limit in _ACTUATOR_LIMITS:
                if not _same(saved[name].get(limit), getattr(actuator, limit)):
                    problems.append(
                        f"actuator {name} {limit} was {saved[name].get(limit)}, now {getattr(actuator, limit)}"
                    )
    if not _same(dict(interface.default_joint_pos), dict(robot.init_state.joint_pos)):
        problems.append("the default joint pose differs")
    if not math.isclose(interface.control_dt, env_cfg.sim.dt * env_cfg.decimation):
        problems.append(f"the control period was {interface.control_dt} s")
    return problems


def _wanted_term(saved: Term, term, mdp, command_width: int) -> tuple:
    """
    @brief (func, params) that reproduce ``saved``, given the term's current config (None if it has none).

    @param saved The saved term.
    @param term The current config's term of the same name, or None.
    @param mdp The task's mdp module, where observation functions are looked up.
    @param command_width Command width the model was trained with.
    @return (func, params) for the ObservationTermCfg.
    """
    if saved.name == "velocity_commands" and command_width < _FULL_COMMAND:
        return mdp.commands_head, {"command_name": saved.params["command_name"], "width": command_width}
    func = getattr(mdp, saved.func)
    params = dict(saved.params)
    if saved.func == "JointVelFiltered":
        # the filter is part of the policy's input; the noise is not, so play keeps its own amount (none)
        keeps_noise = term is not None and term.func is func
        params["noise_amp"] = term.params.get("noise_amp", 0.0) if keeps_noise else 0.0
    return func, params


def apply(
    interface: PolicyInterface, env_cfg, agent_cfg, *, mdp, obs_term_cls, overridden=()
) -> tuple[list[str], list[str]]:
    """
    @brief Edit the configs, before the environment is created, so they match the model.

    @param interface Interface read from the model's params/env.yaml.
    @param env_cfg Environment config to edit in place.
    @param agent_cfg Agent config to edit in place (obs_groups).
    @param mdp The task's ``mdp`` module, where the observation functions are looked up.
    @param obs_term_cls ``ObservationTermCfg``, for terms the current config does not have.
    @param overridden Config paths set on the command line (:func:`override_keys`); those are left alone.
    @return (changes made, saved settings not applied because of an override), as printable lines.
    @throws UnsupportedModel The model needs something the environment no longer provides. Nothing was modified.
    """
    problems = [*interface.problems, *_robot_problems(interface, env_cfg)]
    if problems:
        raise UnsupportedModel("this model cannot be played in the current environment: " + "; ".join(problems))
    changes: list[str] = []
    kept: list[str] = []

    def put(obj, attribute: str, value, path: str) -> None:
        """
        @brief Set one config attribute unless it already matches or the user overrode it, and record what happened.

        @param obj Config object to change.
        @param attribute Attribute name on obj.
        @param value Value the model was trained with.
        @param path Dotted config path, for the report and the override check.
        """
        current = getattr(obj, attribute)
        if _same(current, value):
            return
        if _overridden(path, overridden):
            kept.append(f"{path}: your override ({current}) stays, the model was trained with {value}")
        else:
            setattr(obj, attribute, value)
            changes.append(f"{path}: {current} -> {value}")

    for group_name, saved_group in (("policy", interface.policy), ("critic", interface.critic)):
        if saved_group is None:
            continue
        group = getattr(env_cfg.observations, group_name)
        path = f"env.observations.{group_name}"
        put(group, "history_length", saved_group.history_length, f"{path}.history_length")
        present = [k for k, v in group.__dict__.items() if k not in _GROUP_SETTINGS and v is not None]
        for saved in saved_group.terms:
            term = group.__dict__.get(saved.name)
            func, params = _wanted_term(saved, term, mdp, interface.command_width)
            if term is None:
                setattr(group, saved.name, obs_term_cls(func=func, params=params, clip=saved.clip, scale=saved.scale))
                continue
            if (term.func is func and _same(term.params, params) and _same(term.clip, saved.clip)
                    and _same(term.scale, saved.scale)):
                continue
            term_path = f"{path}.{saved.name}"
            if _overridden(term_path, overridden):
                kept.append(f"{term_path}: your override stays, the term is not rebuilt from the saved settings")
                continue
            term.func, term.params, term.clip, term.scale, term.noise = func, params, saved.clip, saved.scale, None
            changes.append(f"{term_path}: {func.__name__}({', '.join(f'{k}={v}' for k, v in params.items())})")

        # Isaac Lab's ObservationManager concatenates the terms in attribute order and skips the ones set to None.
        wanted = [t.name for t in saved_group.terms]
        if present != wanted:
            terms = {k: group.__dict__.pop(k) for k in list(group.__dict__) if k not in _GROUP_SETTINGS}
            for name in wanted:
                group.__dict__[name] = terms.pop(name)
            for name in terms:
                group.__dict__[name] = None
            changes.append(f"{path} terms: {', '.join(present)} -> {', '.join(wanted)}")

    critic_reads = "critic" if interface.critic else "policy"
    put(agent_cfg, "obs_groups", {**agent_cfg.obs_groups, "critic": [critic_reads]}, "agent.obs_groups")
    for name, actuator in env_cfg.scene.robot.actuators.items():
        for attribute in ("stiffness", "damping"):
            put(actuator, attribute, interface.actuators[name][attribute],
                f"env.scene.robot.actuators.{name}.{attribute}")
    put(env_cfg.actions.joint_pos, "scale", interface.action_scale, "env.actions.joint_pos.scale")
    return changes, kept


# ----------------------------------------------------------------------------------------------------------------------
# Deploy profiles
# ----------------------------------------------------------------------------------------------------------------------


def _uniform(interface: PolicyInterface, attribute: str):
    """
    @brief A gain as one number when every actuator group shares it, else the list of values.

    @param interface Interface read from the model's params/env.yaml.
    @param attribute stiffness or damping.
    @return A float, or a sorted list of floats.
    """
    values = interface.gains(attribute)
    return values[0] if len(values) == 1 else values


def _profile_values(interface: PolicyInterface) -> dict:
    """
    @brief The deploy profile keys a model fixes, with the values it was trained with.

    @param interface Interface read from the model's params/env.yaml.
    @return {history_length, kp, kd, joint_vel_filter_hz, action_scale}.
    """
    return {
        "history_length": interface.policy.history_length or 1,
        "kp": _uniform(interface, "stiffness"),
        "kd": _uniform(interface, "damping"),
        "joint_vel_filter_hz": interface.joint_vel_cutoff_hz,
        "action_scale": interface.action_scale,
    }


def deploy_differences(interface: PolicyInterface, profile_path: str) -> list[str]:
    """
    @brief Settings where a deploy profile disagrees with what the model was trained with.

    @param interface Interface read from the model's params/env.yaml.
    @param profile_path Deploy profile YAML to compare.
    @return Printable lines, one per disagreeing key; empty when the profile matches.
    """
    import yaml

    with open(profile_path) as f:
        profile = yaml.safe_load(f) or {}
    profile = {"history_length": 1, "joint_vel_filter_hz": None, **profile}
    return [
        f"{key}: profile {profile.get(key)}, trained {value}"
        for key, value in _profile_values(interface).items()
        if not _same(profile.get(key), value)
    ]


def with_model_settings(profile: dict, interface: PolicyInterface) -> dict:
    """
    @brief A copy of a deploy profile with the model's trained values, for the MuJoCo half of the evaluation.

    @param profile Deploy profile mapping.
    @param interface Interface read from the model's params/env.yaml.
    @return New mapping with the model's values replacing the profile's.
    @throws UnsupportedModel kp or kd differ between actuator groups.
    """
    values = _profile_values(interface)
    if isinstance(values["kp"], list) or isinstance(values["kd"], list):
        raise UnsupportedModel("the MuJoCo runner needs one kp and kd for all joints; pass --mujoco_config")
    return {**profile, **values}


# ----------------------------------------------------------------------------------------------------------------------
# What the scripts call
# ----------------------------------------------------------------------------------------------------------------------


def checkpoint_dims(checkpoint: str) -> tuple[int, int] | None:
    """
    @brief (actor, critic) input sizes of an RSL-RL checkpoint, or None for another kind of network.

    @param checkpoint Checkpoint file (`model_<N>.pt`); its run folder holds params/env.yaml.
    @return (actor, critic) input sizes, or None.
    """
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True).get("model_state_dict", {})
    if "actor.0.weight" not in state or "critic.0.weight" not in state:
        return None
    return int(state["actor.0.weight"].shape[1]), int(state["critic.0.weight"].shape[1])


def dimension_error(checkpoint: str, obs_dims: dict, obs_groups: dict) -> str | None:
    """
    @brief A one-line explanation when the environment's observation sizes do not fit the network, else None.

    @param checkpoint Checkpoint file (`model_<N>.pt`); its run folder holds params/env.yaml.
    @param obs_dims ``observation_manager.group_obs_dim`` of the created environment.
    @param obs_groups The agent config's ``obs_groups``.
    @return The explanation, or None when the sizes fit or the network is not an RSL-RL actor-critic.
    """
    expected = checkpoint_dims(checkpoint)
    if expected is None:
        return None
    built = tuple(sum(obs_dims[g][0] for g in obs_groups[k]) for k in ("policy", "critic"))
    if built == expected:
        return None
    return (
        f"{checkpoint} expects {expected[0]} actor / {expected[1]} critic inputs, but the environment builds"
        f" {built[0]} / {built[1]}. Is params/env.yaml beside the checkpoint, and does an override change the inputs?"
    )


def exit_with_error(message: str) -> None:
    """
    @brief Print and leave with exit code 1. Kit's shutdown turns ``SystemExit`` into exit code 0.

    @param message Error text, printed after [ERROR].
    """
    sys.stdout.flush()  # keep the error after what was already printed, also in a log file
    print(f"[ERROR] {message}", file=sys.stderr, flush=True)
    os._exit(1)


def configure(checkpoint: str, env_cfg, agent_cfg, hydra_args: list[str], deploy_profile: str | None = None):
    """
    @brief Match the configs to ``checkpoint`` and report what happened. Call before ``gym.make``.

    @param checkpoint Checkpoint file (`model_<N>.pt`); its run folder holds params/env.yaml.
    @param env_cfg Environment config to edit in place.
    @param agent_cfg Agent config to edit in place.
    @param hydra_args Hydra arguments from the command line; the paths they set are left alone.
    @param deploy_profile Path of the profile to compare against; by default the one that points at this model, if any.
    @return The model's :class:`PolicyInterface`, or None when nothing is saved beside the checkpoint.
    """
    from isaaclab.managers import ObservationTermCfg

    import model_paths  # src/common, on sys.path in play.py / eval_velocity_tracking.py
    from quadruped_go2_locomotion import mdp

    try:
        interface = load_interface(checkpoint)
        if interface is None:
            print(f"[WARN] no {record_path(checkpoint)}: using the current environment config as it is.")
            return None
        changes, kept = apply(
            interface, env_cfg, agent_cfg, mdp=mdp, obs_term_cls=ObservationTermCfg,
            overridden=override_keys(hydra_args),
        )
    except UnsupportedModel as e:
        exit_with_error(str(e))
    print(f"[INFO] Model inputs: {interface.describe()}")
    if changes:
        print("[INFO] Adjusted the environment to match the model:")
        for line in changes:
            print(f"         {line}")
    else:
        print("[INFO] The environment already matches the model: no changes.")
    for line in kept:
        print(f"[WARN] {line}")
    if interface.command_width < _FULL_COMMAND:
        print("[INFO] This model takes no height command: a commanded height has no effect.")
    profile = deploy_profile or model_paths.deploy_profile_for(checkpoint)
    if profile:
        for line in deploy_differences(interface, profile):
            print(f"[WARN] deploy profile {os.path.basename(profile)} differs from the model: {line}")
    return interface
