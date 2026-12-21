# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Look at a network without a training run: write the viewer's probe folder from a checkpoint or from a profile.

    # a trained network (any run, models/*): its real weights, structure, per-input first-layer weight norms, ONNX for Netron
    ../IsaacLab/_isaac_sim/python.sh src/training/network_snapshot.py --checkpoint models/<name>/model_24999.pt
    # the untrained architecture a profile would train (builds the env once, ~1 min, for the real input widths)
    ../IsaacLab/isaaclab.sh -p src/training/network_snapshot.py --profile rough_c_vision
    # then, on the host
    python3 src/common/network_viewer.py --logdir logs/network_views/<name>

The folder is written under ``logs/network_views/`` (never into ``models/``). It is *static*: no gradients, update ratios or input
usage (those need training data), so the viewer colours layers by weight norm and shows the structure, the weights and how strongly
each input group feeds the first layer. A checkpoint does not record how the critic's observation groups split (``critic`` |
``terrain``), so they show as one combined group; the profile path knows the real split.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import network_probe as probe  # noqa: E402


def _depth_class():
    """``ActorCriticDepthRecurrent``, loaded by path (importing the package would pull in Isaac Lab)."""
    name = "actor_critic_depth"
    if name not in sys.modules:
        path = os.path.join(REPO, "src", "env", "quadruped_go2_locomotion", "agents", "actor_critic_depth.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].ActorCriticDepthRecurrent


def policy_class(class_name: str):
    from rsl_rl.modules import ActorCritic, ActorCriticRecurrent

    classes = {"ActorCritic": ActorCritic, "ActorCriticRecurrent": ActorCriticRecurrent}
    if class_name == "ActorCriticDepthRecurrent":
        return _depth_class()
    if class_name not in classes:
        raise ValueError(f"policy class {class_name!r} is not one this viewer knows ({sorted(classes)} + ActorCriticDepthRecurrent)")
    return classes[class_name]


# ------------------------------------------------------------------------------------------------------- writing


def write_static_snapshot(policy: torch.nn.Module, layout: dict, out_dir: str, source: str) -> str:
    """The viewer's folder for a network with no training behind it: meta (``static``), one array file, ONNX. No snapshots."""
    os.makedirs(out_dir, exist_ok=True)
    layers = probe.discover_layers(policy)
    names = {la.name for la in layers}
    weights = {la.name: [] for la in layers}
    counts = {la.name: 0 for la in layers}
    for pname, param in policy.named_parameters():
        layer = probe._layer_of(pname, names)
        if layer in weights:
            weights[layer].append(param.detach().flatten())
            counts[layer] += param.numel()
    layer_rows = probe.layer_meta(layers)
    for row in layer_rows:
        row["n_params"] = counts[row["name"]]
    meta = {
        "static": True, "source": source, "every": 0, "max_grad_norm": None, "layout": layout, "layers": layer_rows,
        "obs_groups": {k: list(v) for k, v in policy.obs_groups.items()},
    }
    with open(os.path.join(out_dir, "probe_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    arrays = {f"weight_norm/{n}": np.array(float(torch.cat(w).norm())) for n, w in weights.items() if w}
    arrays.update({f"column_norm/{g}": v for g, v in probe.column_norms(policy, layout).items()})
    arrays.update(probe.weight_samples(policy, layers))
    np.savez(os.path.join(out_dir, "probe_latest.npz"), iter=np.array(0), **arrays)
    try:
        probe.export_onnx(policy, layout, out_dir)
    except Exception as exc:  # noqa: BLE001 -- the Netron drawing is a convenience
        print(f"[snapshot] ONNX export for Netron skipped: {type(exc).__name__}: {exc}")
    return out_dir


def default_out_dir(checkpoint_or_name: str) -> str:
    """``logs/network_views/<run folder>_<model>`` for a checkpoint, ``logs/network_views/<name>`` otherwise; never ``models/``."""
    if checkpoint_or_name.endswith(".pt"):
        run = os.path.basename(os.path.dirname(os.path.abspath(checkpoint_or_name)))
        label = f"{run}_{os.path.splitext(os.path.basename(checkpoint_or_name))[0]}"
    else:
        label = checkpoint_or_name
    return os.path.join(REPO, "logs", "network_views", label)


# ------------------------------------------------------------------------------------------------------- building


def build_policy(class_name: str, kwargs: dict, obs_groups: dict, widths: dict[str, int], num_actions: int, seed: int = 0):
    """A freshly initialised policy whose observation groups have the given widths."""
    from tensordict import TensorDict

    obs = TensorDict({g: torch.zeros(2, w) for g, w in widths.items()}, batch_size=[2])
    clean = {k: (False if v == {} else v) for k, v in kwargs.items() if k != "class_name"}  # an unset flag is stored as {}
    torch.manual_seed(seed)
    return policy_class(class_name)(obs, obs_groups, num_actions, **clean)


def _hidden_dims(state: dict, prefix: str) -> list[int]:
    keys = sorted((int(k.split(".")[1]), k) for k in state if k.startswith(f"{prefix}.") and k.endswith(".weight"))
    return [state[k].shape[0] for _, k in keys][:-1]


def load_checkpoint_policy(path: str):
    """``(policy, layout, source)`` from a ``model_N.pt``: the architecture from the run's ``params/agent.yaml`` (inferred from
    the weights for a plain MLP when it is missing), the weights from the file."""
    state = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    agent_path = os.path.join(os.path.dirname(os.path.abspath(path)), "params", "agent.yaml")
    agent = None
    if os.path.isfile(agent_path):
        import yaml

        with open(agent_path) as f:
            agent = yaml.unsafe_load(f)  # Isaac Lab's dump may hold python tuples
    recurrent = "memory_a.rnn.weight_ih_l0" in state
    if agent is None and "depth_encoder.conv.0.weight" in state:
        raise ValueError(f"{path}: a depth policy needs params/agent.yaml next to the checkpoint (the image size is not in the weights)")
    pcfg = dict((agent or {}).get("policy") or {})
    class_name = pcfg.get("class_name") or ("ActorCriticRecurrent" if recurrent else "ActorCritic")
    if agent is None:
        pcfg.update(actor_hidden_dims=_hidden_dims(state, "actor"), critic_hidden_dims=_hidden_dims(state, "critic"))
        if recurrent:
            gru = state["memory_a.rnn.weight_hh_l0"]
            pcfg.update(rnn_type="gru" if gru.shape[0] == 3 * gru.shape[1] else "lstm", rnn_hidden_dim=gru.shape[1])
    groups = {k: list(v) for k, v in ((agent or {}).get("obs_groups") or {"policy": ["policy"], "critic": ["critic"]}).items()}

    def first_in(side: str, memory: str) -> int:
        key = f"{memory}.rnn.weight_ih_l0"
        return int(state[key].shape[1] if key in state else state[f"{side}.0.weight"].shape[1])

    actor_in, critic_in = first_in("actor", "memory_a"), first_in("critic", "memory_c")
    last_actor = max(int(k.split(".")[1]) for k in state if k.startswith("actor.") and k.endswith(".weight"))
    num_actions = int(state[f"actor.{last_actor}.weight"].shape[0])

    depth_group = pcfg.get("depth_group") if class_name == "ActorCriticDepthRecurrent" else None
    proprio = [g for g in groups["policy"] if g != depth_group]
    proprio_name, critic_name = "+".join(proprio), "+".join(groups["critic"])
    widths = {proprio_name: actor_in - (int(pcfg["depth_latent"]) if depth_group else 0), critic_name: critic_in}
    policy_groups = [proprio_name]
    images = {}
    if depth_group:
        widths[depth_group] = int(pcfg["depth_h"]) * int(pcfg["depth_w"])
        policy_groups.append(depth_group)
        images[depth_group] = (int(pcfg["depth_h"]), int(pcfg["depth_w"]))
    obs_groups = {"policy": policy_groups, "critic": [critic_name]}
    policy = build_policy(class_name, pcfg, obs_groups, widths, num_actions)
    policy.load_state_dict(state, strict=True)
    layout = probe.layout_from_dims({g: [(g, w)] for g, w in widths.items()}, images=images)
    return policy, layout, f"checkpoint {path}"


def snapshot_from_profile(name: str, out_dir: str, task: str | None = None, phase: int | None = None, seed: int = 0):
    """The untrained policy a profile would train, with the real input widths of its environment. Needs Isaac Lab."""
    import train_profile as tp

    profile = tp.load_profile(tp.resolve_profile_path(name))
    idx = (phase - 1) if phase else len(profile.phases) - 1
    overrides = tp.format_overrides(tp.effective_overrides(profile, idx))
    from isaaclab.app import AppLauncher

    AppLauncher(headless=True)
    import gymnasium as gym
    from profile_resolve import resolve_cfgs

    task = task or profile.task
    env_cfg, agent_cfg = resolve_cfgs(task, overrides)
    env_cfg.scene.num_envs = 2
    env = gym.make(task, cfg=env_cfg)
    try:
        dims = env.unwrapped.observation_manager.group_obs_dim
        agent = agent_cfg.to_dict()
        used = {g for side in agent["obs_groups"].values() for g in side}
        widths = {g: int(dims[g][0]) for g in used}
        policy = build_policy(agent["policy"]["class_name"], agent["policy"], agent["obs_groups"], widths,
                              int(env.unwrapped.action_manager.total_action_dim), seed)
        layout = {g: v for g, v in probe.layout_from_env(env).items() if g in used}
        return write_static_snapshot(policy, layout, out_dir, source=f"profile {name} (untrained, seed {seed})")
    finally:
        env.close()


# ------------------------------------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--checkpoint", help="a model_N.pt (the run's params/agent.yaml next to it describes the network)")
    what.add_argument("--profile", help="a training profile name: the untrained architecture it would train")
    parser.add_argument("--task", default=None, help="with --profile: build this task instead of the profile's")
    parser.add_argument("--phase", type=int, default=None, help="with --profile: 1-based phase (default: the last)")
    parser.add_argument("--seed", type=int, default=0, help="with --profile: weight initialisation seed")
    parser.add_argument("--out", default=None, help="folder to write (default: logs/network_views/<name>)")
    args = parser.parse_args(argv)
    if args.checkpoint:
        out = args.out or default_out_dir(args.checkpoint)
        policy, layout, source = load_checkpoint_policy(args.checkpoint)
        write_static_snapshot(policy, layout, out, source)
    else:
        out = args.out or default_out_dir(args.profile)
        snapshot_from_profile(args.profile, out, args.task, args.phase, args.seed)
    print(f"[snapshot] wrote {out}")
    print(f"[snapshot] view: python3 src/common/network_viewer.py --logdir {os.path.relpath(out, REPO)}")
    print(f"[snapshot] wiring: netron {os.path.relpath(os.path.join(out, 'actor.onnx'), REPO)}")
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    if "--profile" in sys.argv:  # closing Kit can hang or swallow the exit status; leave with the real one
        os._exit(code)
    sys.exit(code)
