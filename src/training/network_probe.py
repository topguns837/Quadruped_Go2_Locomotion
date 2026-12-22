# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Read-only probe of the policy network during training (docs/network_visualizer_plan.md).

Every ``every`` iterations it measures, without changing a loss, a weight or any random stream:

* per layer: the gradient norm BEFORE clipping, the relative weight change of the update (``|dw|/|w|``) and the share of
  dead (saturated) units;
* the share of minibatch steps whose total gradient norm exceeded ``max_grad_norm`` (clipping fired);
* which inputs the actions depend on: sqrt(sum of (d mean_action / d input)^2) per input feature over 256 states taken from
  the rollout storage, and each input group's share of the total. The depth image counts as one group.

and writes them to TensorBoard (scalars ``Probe/...`` and per-layer histograms, read with ``tensorboard --logdir <run>``),
to ``<run>/probe/probe.jsonl`` + ``probe_latest.npz`` (what ``src/common/network_viewer.py`` reads) and, once, to
``probe_meta.json`` with the layer list and input layout plus ``actor.onnx`` / ``critic.onnx`` for ``netron``.

It is generic over layers (Linear, Conv2d, GRU/LSTM), so it works for the MLP actor-critics (Train A, B) and the depth
CNN + GRU one (Train C). Any error disables the probe with a warning; training goes on.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

DEAD_PREACTIVATION = -4.0
"""A Linear/Conv unit whose pre-activation never exceeds this on the sampled states is saturated (ELU's slope there is ~0.02)."""
RNN_SATURATION = 0.95
"""A recurrent unit counts as saturated when |h| is above this."""


# ------------------------------------------------------------------------------------------------------- layers, layout


@dataclass(frozen=True)
class LayerInfo:
    name: str
    kind: str  # linear | conv | rnn
    group: str  # first path segment: actor, critic, memory_a, depth_encoder, ...
    in_features: int
    out_features: int
    is_output: bool = False  # the last Linear of the actor / critic MLP: no activation after it


def discover_layers(policy: nn.Module) -> list[LayerInfo]:
    """Every Linear, Conv2d and GRU/LSTM of ``policy``, in module order."""
    layers: list[LayerInfo] = []
    for name, module in policy.named_modules():
        group = name.split(".")[0]
        if isinstance(module, nn.Linear):
            layers.append(LayerInfo(name, "linear", group, module.in_features, module.out_features))
        elif isinstance(module, nn.Conv2d):
            layers.append(LayerInfo(name, "conv", group, module.in_channels, module.out_channels))
        elif isinstance(module, (nn.GRU, nn.LSTM)):
            layers.append(LayerInfo(name, "rnn", group, module.input_size, module.hidden_size))
    for mlp in ("actor", "critic"):
        linears = [i for i, la in enumerate(layers) if la.group == mlp and la.kind == "linear"]
        if linears:
            layers[linears[-1]] = LayerInfo(**{**asdict(layers[linears[-1]]), "is_output": True})
    return layers


def layout_from_dims(
    group_terms: dict[str, list[tuple[str, int]]], history: dict[str, int] | None = None,
    images: dict[str, tuple[int, int]] | None = None,
) -> dict:
    """``{group: {width, terms: [{name, start, width, history}], image?}}``. Term widths include the history (the flat
    layout is term-major, frames newest last), exactly what the observation manager reports."""
    history = history or {}
    layout: dict = {}
    for group, terms in group_terms.items():
        start, rows = 0, []
        for name, width in terms:
            rows.append({"name": name, "start": start, "width": int(width), "history": int(history.get(group, 1))})
            start += int(width)
        layout[group] = {"width": start, "terms": rows}
        if images and group in images:
            layout[group]["image"] = [int(images[group][0]), int(images[group][1])]
    return layout


def layout_from_env(env) -> dict:
    """The input layout of every observation group of a built Isaac Lab env (``env`` may be wrapped)."""
    base = env.unwrapped
    manager = base.observation_manager
    group_terms = {
        group: [(name, int(np.prod(dim))) for name, dim in zip(names, manager.group_obs_term_dim[group])]
        for group, names in manager.active_terms.items()
    }
    history = {g: int(getattr(getattr(base.cfg.observations, g), "history_length", None) or 1) for g in group_terms}
    images = {}
    depth = getattr(base.cfg, "depth", None)
    if depth is not None and "depth" in group_terms:
        images["depth"] = (depth.image.height, depth.image.width)
    return layout_from_dims(group_terms, history, images)


SAMPLE_UNITS = 24
"""Neurons drawn per side of a Linear layer in the viewer's neuron view (evenly spaced through the layer)."""


def sample_indices(n: int, k: int = SAMPLE_UNITS) -> list[int]:
    """At most ``k`` evenly spaced indices of ``range(n)``, always including the first and the last."""
    return list(range(n)) if n <= k else sorted(set(np.linspace(0, n - 1, k).round().astype(int).tolist()))


def _signed_norm(t: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
    """Strength of a group of weights as one number: its norm, signed by the sum (so excitatory / inhibitory links show)."""
    return t.norm(dim=dims) * torch.sign(t.sum(dim=dims))


def _unit_matrix(la: LayerInfo, module: nn.Module, prev: LayerInfo | None, encoder_out: int | None) -> tuple[torch.Tensor, int]:
    """``(units x inputs-of-the-previous-drawn-stage, column offset)`` of one layer, every unit being a neuron (Linear), a
    channel (Conv2d: one number per out-channel x in-channel kernel) or a hidden unit (GRU / LSTM: the input weights of all
    gates folded into one number per unit and input).

    - A Linear straight after a CNN has one column per pixel of every channel: its columns are folded back to channels.
    - The actor's RNN takes ``proprio ++ encoder latent``: only the columns of the latent come from a drawn stage, the
      others (the raw proprio inputs) are drawn as a box.
    """
    if la.kind == "conv":
        return _signed_norm(module.weight.detach(), (2, 3)), 0
    if la.kind == "rnn":
        weight = module.weight_ih_l0.detach()  # (gates*H, In)
        gates = weight.shape[0] // la.out_features
        folded = _signed_norm(weight.reshape(gates, la.out_features, -1), (0,))
        if encoder_out:
            return folded[:, -encoder_out:], la.in_features - encoder_out
        return folded, 0
    weight = module.weight.detach()
    if prev is not None and prev.kind == "conv" and prev.group == la.group:
        return _signed_norm(weight.reshape(weight.shape[0], prev.out_features, -1), (2,)), 0
    return weight, 0


def _drawn_inputs(la: LayerInfo, layers: list[LayerInfo]) -> tuple[LayerInfo | None, int | None]:
    """The layer drawn just before ``la`` in its pipeline, and (for the actor RNN) how many of its inputs come from the encoder."""
    i = layers.index(la)
    prev = layers[i - 1] if i else None
    encoder_out = None
    if la.kind == "rnn":
        encoders = [x for x in layers if x.group == "depth_encoder"]
        if encoders and la.group == "memory_a" and not any(x.group == "visual_proj" for x in layers):
            encoder_out = encoders[-1].out_features
    return prev, encoder_out


def _sample_spec(la: LayerInfo, layers: list[LayerInfo]) -> tuple[list[int], list[int]]:
    """Rows and columns (indices into ``_unit_matrix``) of the sample drawn for ``la``."""
    prev, encoder_out = _drawn_inputs(la, layers)
    cols = encoder_out if encoder_out else (prev.out_features if (la.kind == "linear" and prev is not None and prev.kind == "conv"
                                                                  and prev.group == la.group) else la.in_features)
    return sample_indices(la.out_features), sample_indices(cols)


def weight_samples(policy: nn.Module, layers: list[LayerInfo]) -> dict[str, np.ndarray]:
    """``sample/<layer>``: the fixed ``sample_indices`` units x inputs of every layer's connection strengths (neuron view).
    Linear: the weights. Conv: one signed kernel norm per channel pair. RNN: input weights folded over the gates."""
    modules = dict(policy.named_modules())
    arrays = {}
    for la in layers:
        prev, encoder_out = _drawn_inputs(la, layers)
        matrix, _ = _unit_matrix(la, modules[la.name], prev, encoder_out)
        rows, cols = _sample_spec(la, layers)
        arrays[f"sample/{la.name}"] = matrix[torch.as_tensor(rows, device=matrix.device)][:, torch.as_tensor(cols, device=matrix.device)].cpu().numpy()
    return arrays


def layer_meta(layers: list[LayerInfo]) -> list[dict]:
    """The layer list of ``probe_meta.json``; every layer also names the sampled units (rows) and inputs (columns)."""
    out = []
    for la in layers:
        rows, cols = _sample_spec(la, layers)
        _, encoder_out = _drawn_inputs(la, layers)
        offset = la.in_features - encoder_out if encoder_out else 0
        out.append({**asdict(la), "sample_out": rows, "sample_in": [c + offset for c in cols]})
    return out


# ------------------------------------------------------------------------------------------------------- forward passes


def sample_hidden(saved, steps: torch.Tensor, envs: torch.Tensor):
    """Stored RNN hidden states ``[T](layers, N, H)`` (GRU: one tensor, LSTM: two) -> ``(layers, S, H)`` for the sampled
    (step, env) pairs; None when the policy is not recurrent."""
    if saved is None:
        return None
    picked = [s[steps, :, envs, :].permute(1, 0, 2).contiguous() for s in saved]  # advanced indices first: (S, layers, H)
    return picked[0] if len(picked) == 1 else tuple(picked)


def _rnn_out(memory: nn.Module, x: torch.Tensor, hidden):
    """Run the policy's own RNN on a batch without touching its live ``hidden_state`` (``Memory.forward`` would)."""
    out, _ = memory.rnn(x.unsqueeze(0), hidden)
    return out.squeeze(0)


def actor_mean(policy: nn.Module, obs, hidden=None) -> torch.Tensor:
    """The actor's mean action, the same path as ``act_inference``, with no side effects on the policy."""
    if hasattr(policy, "visual_proj"):  # ActorCriticPerceptive: GRU on the picture only, proprio joins at the actor MLP
        feature = policy.depth_encoder(obs[policy.depth_group]) if policy.encoder_kind == "small_cnn" else obs[policy.depth_group]
        h = _rnn_out(policy.memory_a, policy.visual_proj(feature), hidden)
        return policy.actor(torch.cat((policy._proprio(obs), h), dim=-1))
    x = policy.actor_obs_normalizer(policy.get_actor_obs(obs))
    if hasattr(policy, "memory_a"):
        x = _rnn_out(policy.memory_a, x, hidden)
    out = policy.actor(x)
    return out[..., 0, :] if getattr(policy, "state_dependent_std", False) else out


def critic_value(policy: nn.Module, obs, hidden=None) -> torch.Tensor:
    x = getattr(policy, "critic_obs_normalizer", torch.nn.Identity())(policy.get_critic_obs(obs))
    if hasattr(policy, "memory_c"):
        x = _rnn_out(policy.memory_c, x, hidden)
    return policy.critic(x)


def _dead_hooks(policy: nn.Module, layers: list[LayerInfo], store: dict[str, float]):
    handles = []
    modules = dict(policy.named_modules())
    for info in layers:
        if info.is_output:
            continue

        def hook(_module, _inputs, output, name=info.name, kind=info.kind):
            if kind == "rnn":
                store[name] = float((output[0].abs() > RNN_SATURATION).float().mean())
            else:
                flat = output.detach().movedim(1, -1).reshape(-1, output.shape[1]) if output.dim() > 2 else output.detach()
                store[name] = float((flat.max(dim=0).values < DEAD_PREACTIVATION).float().mean())

        handles.append(modules[info.name].register_forward_hook(hook))
    return handles


def input_usage(policy: nn.Module, obs, hidden_actor, layout: dict, obs_critic=None, hidden_critic=None) -> dict:
    """Per-feature and per-group sensitivity of the actor's mean action, plus dead units of the layers on the way.

    ``obs`` is a mapping group -> (S, width) tensor (a TensorDict of S sampled states). Returns
    ``features`` {group: (width,) array}, ``share`` {group: fraction of the total squared sensitivity} and ``dead``.
    """
    groups = list(policy.obs_groups["policy"])
    layers = discover_layers(policy)
    dead: dict[str, float] = {}
    handles = _dead_hooks(policy, layers, dead)
    try:
        inputs = {g: obs[g].detach().clone().requires_grad_(True) for g in groups}
        with torch.backends.cudnn.flags(enabled=False):  # cuDNN's RNN backward refuses to run outside training mode
            mean = actor_mean(policy, inputs, hidden_actor)
            squares = {g: torch.zeros(inputs[g].shape[1], device=mean.device) for g in groups}
            for k in range(mean.shape[-1]):
                grads = torch.autograd.grad(mean[:, k].sum(), [inputs[g] for g in groups], retain_graph=k < mean.shape[-1] - 1)
                for g, grad in zip(groups, grads):
                    squares[g] += grad.pow(2).sum(dim=0)
        with torch.no_grad():
            critic_value(policy, obs_critic if obs_critic is not None else obs, hidden_critic)
    finally:
        for h in handles:
            h.remove()
    total = sum(float(s.sum()) for s in squares.values())
    return {
        "features": {g: s.sqrt().cpu().numpy() for g, s in squares.items()},
        "share": {g: (float(s.sum()) / total if total > 0 else 0.0) for g, s in squares.items()},
        "dead": dead,
    }


def column_norms(policy: nn.Module, layout: dict) -> dict[str, np.ndarray]:
    """Norm of the first layer's weight column of every input feature (needs no data). Groups the network encodes first
    (the depth image) have no column of their own: NaN."""
    # ActorCriticPerceptive: the proprio columns are the first columns of the actor MLP (the GRU only sees the picture)
    use_gru = hasattr(policy, "memory_a") and not hasattr(policy, "visual_proj")
    weight = (policy.memory_a.rnn.weight_ih_l0 if use_gru else policy.actor[0].weight).detach()
    plain = list(getattr(policy, "proprio_groups", None) or policy.obs_groups["policy"])
    out, col = {}, 0
    for g in policy.obs_groups["policy"]:
        width = layout[g]["width"]
        if g in plain:
            out[g] = weight[:, col:col + width].norm(dim=0).cpu().numpy()
            col += width
        else:
            out[g] = np.full(width, np.nan)
    return out


# ------------------------------------------------------------------------------------------------------- onnx for netron


class _MlpPath(nn.Module):
    """The actor's (or critic's) real forward path on plain tensors, one per observation group, for ``torch.onnx.export``."""

    def __init__(self, policy: nn.Module, side: str):
        super().__init__()
        self.policy, self.side = policy, side
        self.groups = list(policy.obs_groups["policy" if side == "actor" else "critic"])

    def forward(self, *tensors):
        obs = dict(zip(self.groups, tensors))
        return actor_mean(self.policy, obs) if self.side == "actor" else critic_value(self.policy, obs)


def export_onnx(policy: nn.Module, layout: dict, out_dir: str) -> list[str]:
    """``actor.onnx`` and ``critic.onnx`` for viewing in Netron (the true op graph, CNN and GRU included). NOT a deploy export."""
    copy_of = copy.deepcopy(policy).cpu().eval()
    written = []
    for side in ("actor", "critic"):
        wrapper = _MlpPath(copy_of, side).eval()
        dummies = tuple(torch.zeros(1, layout[g]["width"]) for g in wrapper.groups)
        path = os.path.join(out_dir, f"{side}.onnx")
        torch.onnx.export(wrapper, dummies, path, input_names=wrapper.groups, output_names=["out"], opset_version=17,
                          dynamo=False)
        written.append(path)
    return written


# ------------------------------------------------------------------------------------------------------- the probe


def _layer_of(param_name: str, layer_names: set[str]) -> str:
    owner = param_name.rsplit(".", 1)[0]
    if owner in layer_names:
        return owner
    return "action_std" if param_name in ("std", "log_std") else "_other"


class NetworkProbe:
    """Wraps ``runner.alg.update`` (as ``train.py`` already wraps ``runner.save``) and probes every ``every`` iterations."""

    def __init__(self, runner, layout: dict, out_dir: str, every: int, samples: int = 256, seed: int = 0):
        self.runner, self.layout, self.out_dir, self.every, self.samples = runner, layout, out_dir, int(every), samples
        self.generator = torch.Generator().manual_seed(seed)  # its own stream: the global RNG is never consumed
        self.input_usage_fn = input_usage
        self.disabled = False
        self.calls = 0
        self.last_record: dict | None = None
        self.layers = discover_layers(runner.alg.policy)
        self._layer_names = {la.name for la in self.layers}
        self._pending: dict[str, torch.Tensor] = {}
        self._minibatches: list[dict[str, torch.Tensor]] = []

    # -- setup ---------------------------------------------------------------------------------------------------
    def attach(self) -> NetworkProbe:
        os.makedirs(self.out_dir, exist_ok=True)
        alg = self.runner.alg
        meta = {
            "every": self.every, "max_grad_norm": float(alg.max_grad_norm), "layout": self.layout,
            "layers": layer_meta(self.layers),
            "obs_groups": {k: list(v) for k, v in alg.policy.obs_groups.items()},
        }
        with open(os.path.join(self.out_dir, "probe_meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        try:
            export_onnx(alg.policy, self.layout, self.out_dir)
        except Exception as exc:  # noqa: BLE001 -- the drawing is a convenience, never a reason to stop
            print(f"[probe] ONNX export for Netron skipped: {type(exc).__name__}: {exc}")
        original = alg.update

        def update(*args, **kwargs):
            if self.disabled:
                return original(*args, **kwargs)
            iteration = self.runner.current_learning_iteration + (1 if self.calls > 0 else 0)
            self.calls += 1
            if iteration % self.every != 0:
                return original(*args, **kwargs)
            try:
                before = self._before(iteration)
                armed = self._arm()
            except Exception as exc:  # noqa: BLE001
                self._disable(exc)
                return original(*args, **kwargs)
            try:
                result = original(*args, **kwargs)
            finally:
                self._disarm(armed)
            try:
                self._after(iteration, before)
            except Exception as exc:  # noqa: BLE001
                self._disable(exc)
            return result

        alg.update = update
        return self

    def _disable(self, exc: Exception) -> None:
        self.disabled = True
        print(f"[probe] disabled after {type(exc).__name__}: {exc} (training continues)")

    # -- before the update: input usage, weights ---------------------------------------------------------------
    def _before(self, iteration: int) -> dict:
        alg = self.runner.alg
        storage = alg.storage
        steps_total, envs_total = storage.observations.batch_size[:2]
        count = min(self.samples, steps_total * envs_total)
        flat = torch.randperm(steps_total * envs_total, generator=self.generator)[:count]
        device = next(alg.policy.parameters()).device
        steps, envs = (flat // envs_total).to(device), (flat % envs_total).to(device)
        sample = storage.observations[steps, envs]
        hidden_a = sample_hidden(getattr(storage, "saved_hidden_state_a", None), steps, envs)
        hidden_c = sample_hidden(getattr(storage, "saved_hidden_state_c", None), steps, envs)
        usage = self.input_usage_fn(alg.policy, sample, hidden_a, self.layout, sample, hidden_c)
        return {
            "usage": usage,
            "columns": column_norms(alg.policy, self.layout),
            "weights": {n: p.detach().clone() for n, p in alg.policy.named_parameters()},
        }

    # -- during the update: gradients before clipping ----------------------------------------------------------
    def _arm(self):
        alg = self.runner.alg
        self._pending, self._minibatches = {}, []
        handles = []
        for name, param in alg.policy.named_parameters():
            if param.requires_grad:
                handles.append(param.register_post_accumulate_grad_hook(self._grad_hook(name)))
        handles.append(alg.optimizer.register_step_pre_hook(self._on_step))
        return handles

    def _grad_hook(self, name: str):
        def hook(param):
            self._pending[name] = param.grad.detach().float().pow(2).sum()
        return hook

    def _on_step(self, _optimizer, _args, _kwargs) -> None:
        """Runs right before ``optimizer.step()``, i.e. after one minibatch's backward and its clipping."""
        if self._pending:
            self._minibatches.append(self._pending)
        self._pending = {}

    @staticmethod
    def _disarm(handles) -> None:
        for handle in handles:
            handle.remove()

    # -- after the update: numbers and files ---------------------------------------------------------------------
    def _after(self, iteration: int, before: dict) -> None:
        alg = self.runner.alg
        names = list(self._minibatches[0]) if self._minibatches else []
        squares = torch.stack([torch.stack([mb[n] for n in names]) for mb in self._minibatches]).cpu().numpy() if names else None
        layer_of = {n: _layer_of(n, self._layer_names) for n in names}
        grad_norm: dict[str, float] = {}
        total = np.zeros(0)
        clip_rate = 0.0
        if squares is not None:
            total = np.sqrt(squares.sum(axis=1))
            clip_rate = float((total > float(alg.max_grad_norm)).mean())
            for layer in sorted(set(layer_of.values()) - {"_other"}):
                cols = [i for i, n in enumerate(names) if layer_of[n] == layer]
                grad_norm[layer] = float(np.sqrt(squares[:, cols].sum(axis=1)).mean())
        update_ratio: dict[str, float] = {}
        hist_weights, hist_grads = {}, {}
        for layer in sorted(self._layer_names):
            params = [(n, p) for n, p in alg.policy.named_parameters() if _layer_of(n, self._layer_names) == layer]
            old = torch.cat([before["weights"][n].flatten() for n, _ in params])
            new = torch.cat([p.detach().flatten() for _, p in params])
            update_ratio[layer] = float((new - old).norm() / old.norm().clamp_min(1e-12))
            hist_weights[layer] = new.cpu()
            grads = [p.grad.detach().flatten() for _, p in params if p.grad is not None]
            if grads:
                hist_grads[layer] = torch.cat(grads).cpu()
        usage = before["usage"]
        record = {
            "iter": int(iteration), "grad_norm": grad_norm, "update_ratio": update_ratio, "dead": usage["dead"],
            "clip_rate": clip_rate, "total_grad_norm": float(total.mean()) if total.size else 0.0,
            "usage_share": usage["share"],
        }
        self.last_record = record
        self._write_files(record, usage, before["columns"])
        self._write_tensorboard(record, hist_weights, hist_grads)

    def _write_files(self, record: dict, usage: dict, columns: dict) -> None:
        with open(os.path.join(self.out_dir, "probe.jsonl"), "a") as f:
            f.write(json.dumps(record) + "\n")
        arrays = {f"usage/{g}": v for g, v in usage["features"].items()}
        arrays.update({f"column_norm/{g}": v for g, v in columns.items()})
        arrays.update(weight_samples(self.runner.alg.policy, self.layers))
        tmp = os.path.join(self.out_dir, "probe_latest.tmp.npz")
        np.savez(tmp, iter=np.array(record["iter"]), **arrays)
        os.replace(tmp, os.path.join(self.out_dir, "probe_latest.npz"))

    def _write_tensorboard(self, record: dict, hist_weights: dict, hist_grads: dict) -> None:
        writer = getattr(self.runner, "writer", None)
        if writer is None:
            return
        step = record["iter"]
        for key in ("grad_norm", "update_ratio", "dead"):
            for layer, value in record[key].items():
                writer.add_scalar(f"Probe/{key}/{layer}", value, step)
        for group, share in record["usage_share"].items():
            writer.add_scalar(f"Probe/usage/{group}", share, step)
        writer.add_scalar("Probe/clip_rate", record["clip_rate"], step)
        writer.add_scalar("Probe/total_grad_norm", record["total_grad_norm"], step)
        if hasattr(writer, "add_histogram"):
            for layer, values in hist_weights.items():
                writer.add_histogram(f"Probe/weights/{layer}", values, step)
            for layer, values in hist_grads.items():
                writer.add_histogram(f"Probe/grads/{layer}", values, step)
