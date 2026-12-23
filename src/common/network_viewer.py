# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""One window for the network probe (src/training/network_probe.py): the network drawn as a diagram coloured by the latest
gradients, how those gradients moved over training, and which inputs the policy uses.

Left: the diagram, with a toggle between a **block** view (one box per layer, sized by width) and a **neuron** view (dots
for a fixed sample of each Linear layer, edges coloured by weight sign). Right: gradient norms and update ratios per layer
over iterations, and input usage (share per input group; a term x history-frame heatmap of the latest snapshot).
A slider picks the iteration; "live" follows the newest snapshot. Actor / critic switch.

It reads only ``<run>/probe/`` (written when training runs with ``--probe_every N`` or a profile's ``probe: {every: N}``) and
never touches training. Reading needs numpy + matplotlib only, so run it on the host:

    python3 src/common/network_viewer.py --logdir logs/rsl_rl/go2_rough_c_vision/run_rough_c_vision
    python3 src/common/network_viewer.py --logdir <run> --output /tmp/network.png          # headless, rewritten every --interval s
    python3 src/common/network_viewer.py --logdir <run> --output /tmp/network.png --once --mode neuron --side critic

Other tools on the same data (no code of ours): ``tensorboard --logdir <run>`` has the full history and weight / gradient
histograms under ``Probe/``; ``netron <run>/probe/actor.onnx`` is the interactive wiring of the real graph.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib
import numpy as np

MODES = ("block", "neuron")
SIDES = ("actor", "critic")
VANISHING, EXPLODING = 1e-6, 1e2
_RANK = {"depth_encoder": 0, "visual_proj": 1, "memory_a": 2, "memory_c": 2, "actor": 3, "critic": 3}  # pipeline order of a layer's group
_UNIT_KINDS = ("linear", "conv", "rnn")  # layers drawn as dots in the neuron view (Linear: neurons, Conv: channels, RNN: hidden units)
_SIDE_GROUPS = {"actor": ("depth_encoder", "visual_proj", "memory_a", "actor"), "critic": ("memory_c", "critic")}


# ------------------------------------------------------------------------------------------------------- data


class Run:
    """The probe folder of one run: meta, every snapshot record, and the latest arrays."""

    def __init__(self, logdir: str):
        folder = logdir if os.path.isfile(os.path.join(logdir, "probe_meta.json")) else os.path.join(logdir, "probe")
        if not os.path.isfile(os.path.join(folder, "probe_meta.json")):
            raise FileNotFoundError(f"no probe folder under {logdir}: train with --probe_every N (or `probe: {{every: N}}` in the profile)")
        self.folder = folder
        self.reload()

    def reload(self) -> None:
        with open(os.path.join(self.folder, "probe_meta.json")) as f:
            self.meta = json.load(f)
        self.records: list[dict] = []
        path = os.path.join(self.folder, "probe.jsonl")
        if os.path.isfile(path):
            with open(path) as f:
                for line in f:
                    try:
                        self.records.append(json.loads(line))
                    except json.JSONDecodeError:  # a line still being written
                        break
        self.arrays: dict[str, np.ndarray] = {}
        npz = os.path.join(self.folder, "probe_latest.npz")
        if os.path.isfile(npz):
            try:
                with np.load(npz) as data:
                    self.arrays = {k: data[k] for k in data.files}
            except (OSError, ValueError):  # replaced while reading; the next refresh gets it
                pass

    def pick(self, iteration: int | None) -> dict | None:
        """The record at ``iteration`` (nearest), the newest when None, None when there is no snapshot yet."""
        if not self.records:
            return None
        if iteration is None:
            return self.records[-1]
        return min(self.records, key=lambda r: abs(r["iter"] - iteration))


# ------------------------------------------------------------------------------------------------------- structure


def side_stages(meta: dict, side: str) -> list[dict]:
    """The network of one side as drawable stages: inputs, then layers in pipeline order, then the output."""
    layout = meta["layout"]
    groups = meta["obs_groups"]["policy" if side == "actor" else "critic"]
    stages = []
    for g in groups:
        image = layout[g].get("image")
        # A picture group is raw pixels (width = H*W) or, with a frozen encoder computed inside the observation term (DeFM),
        # a feature vector of some other width: still the picture, but nothing to draw as an image.
        pixels = bool(image) and layout[g]["width"] == image[0] * image[1]
        stages.append({"kind": "input", "label": f"{g} {layout[g]['width']}" + ("" if pixels or not image else " (frozen encoder features)"),
                       "group": g, "width": layout[g]["width"], "image": image if pixels else None, "picture": bool(image)})
    layers = [la for la in meta["layers"] if la["group"] in _SIDE_GROUPS[side]]
    layers = sorted(layers, key=lambda la: _RANK[la["group"]])  # stable: module order inside a group
    for la in layers:
        plain = la["name"].split(".", 1)[-1] if la["group"] == "depth_encoder" else la["name"]  # "head.1" instead of "depth_encoder.head.1"
        short = {"conv": f"conv {la['name'].rsplit('.', 1)[-1]}\n{la['out_features']} ch", "rnn": f"RNN\n{la['out_features']}"}.get(
            la["kind"], f"{plain}\n{la['out_features']}")
        stages.append({"kind": la["kind"], "layer": la["name"], "label": short, "width": la["out_features"], "info": la})
    out = next((la for la in reversed(layers) if la["kind"] == "linear"), None)
    stages.append({"kind": "output", "label": ("actions" if side == "actor" else "value") + f" {out['out_features'] if out else ''}",
                   "width": out["out_features"] if out else 1})
    return stages


def usage_grid(group_layout: dict, usage: np.ndarray) -> tuple[list[str], np.ndarray]:
    """``(term names, grid)``: rows = terms, columns = history frames (oldest first), value = summed sensitivity of that frame.
    The flat layout is term-major with frames inside a term, newest last."""
    rows, vectors = [], []
    for term in group_layout["terms"]:
        history = max(int(term["history"]), 1)
        block = np.asarray(usage[term["start"]:term["start"] + term["width"]], dtype=float)
        rows.append(term["name"])
        vectors.append(block.reshape(history, -1).sum(axis=1))
    width = max(len(v) for v in vectors) if vectors else 0
    grid = np.full((len(vectors), width), np.nan)
    for i, v in enumerate(vectors):
        grid[i, width - len(v):] = v  # newest frames line up on the right
    return rows, grid


# ------------------------------------------------------------------------------------------------------- drawing


def _norm_for(values: list[float]):
    from matplotlib.colors import LogNorm

    finite = [v for v in values if v and np.isfinite(v) and v > 0]
    if not finite:
        return None
    lo, hi = min(finite), max(finite)
    return LogNorm(vmin=lo, vmax=hi if hi > lo else lo * 10)


def _color(norm, value, cmap):
    return "#c8c8c8" if (norm is None or not value or not np.isfinite(value) or value <= 0) else cmap(norm(value))


def _chain(stages: list[dict]):
    """Edges of the diagram as (from stage index, to stage index): inputs go to their consumer, the rest in order."""
    n_inputs = sum(s["kind"] == "input" for s in stages)
    body = list(range(n_inputs, len(stages)))
    encoder = next((i for i in body if stages[i].get("info", {}).get("group") == "depth_encoder"), None)
    rnn = next((i for i in body if stages[i]["kind"] == "rnn"), None)
    # ActorCriticPerceptive (a visual_proj layer exists): proprio inputs go straight into the actor MLP, not into the GRU
    perceptive = any(stages[i].get("info", {}).get("group") == "visual_proj" for i in body)
    mlp = next((i for i in body if stages[i].get("info", {}).get("group") == "actor"), None) if perceptive else None
    edges = []
    proj = next((i for i in body if stages[i].get("info", {}).get("group") == "visual_proj"), None)
    for i in range(n_inputs):
        if stages[i]["picture"] and encoder is not None:
            edges.append((i, encoder))
        elif stages[i]["picture"] and proj is not None:  # features already computed: straight into the picture's Linear
            edges.append((i, proj))
        elif mlp is not None:
            edges.append((i, mlp))
        else:
            edges.append((i, rnn if rnn is not None else body[0]))
    edges += list(zip(body[:-1], body[1:]))
    return edges


def draw_diagram(ax, cax, run: Run, side: str, mode: str, record: dict | None) -> None:
    from matplotlib import colormaps
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Arc, Rectangle

    cmap = colormaps["viridis"]
    stages = side_stages(run.meta, side)
    grads = (record or {}).get("grad_norm", {})
    colour_label = "gradient norm per layer (before clipping)"
    if not grads:  # a static view (checkpoint / profile) has no gradients: colour by weight norm
        grads = {k.split("/", 1)[1]: float(v) for k, v in run.arrays.items() if k.startswith("weight_norm/")}
        colour_label = "weight norm per layer (static view)"
    norm = _norm_for([grads.get(s.get("layer")) for s in stages if s.get("layer")])
    n_inputs = sum(s["kind"] == "input" for s in stages)
    columns = [0] * n_inputs + list(range(1, len(stages) - n_inputs + 1))
    arrays = run.arrays
    ax.set_axis_off()
    ax.set_xlim(-0.7, columns[-1] + 0.7)
    ax.set_ylim(-1.5, 1.35)  # the strip below -1.15 holds the colour scale

    first = stages[n_inputs] if len(stages) > n_inputs else None
    sampled_first = bool(first and first["kind"] in ("linear", "rnn") and f"sample/{first['layer']}" in arrays)
    neuron_inputs = mode == "neuron" and sampled_first

    # vertical placement of the input boxes and the (centred) rest
    centers = {}
    for k in range(n_inputs):
        centers[k] = 0.0 if n_inputs == 1 else 0.55 - 1.1 * k / (n_inputs - 1)
    if neuron_inputs:
        centers = {k: 0.0 for k in range(n_inputs)}
    for k in range(n_inputs, len(stages)):
        centers[k] = 0.0
    widest = max(float(s.get("width") or 1) for s in stages)

    def height(stage):
        return 0.15 + 0.6 * np.log10(max(float(stage.get("width") or 1), 1.0) + 1) / np.log10(widest + 1)

    boxes = {}
    dots: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # stage -> (x, y) of its drawn neurons
    for k, stage in enumerate(stages):
        x, cy = columns[k], centers[k]
        if neuron_inputs and stage["kind"] == "input":
            continue  # drawn as one column of sampled input features below
        layer_value = grads.get(stage.get("layer"))
        colour = _color(norm, layer_value, cmap) if stage.get("layer") else ("#9ecae1" if stage["kind"] == "input" else "#fdd0a2")
        sample = arrays.get(f"sample/{stage.get('layer')}") if stage["kind"] in _UNIT_KINDS else None
        if mode == "neuron" and sample is not None:
            ys = np.linspace(0.9, -0.9, sample.shape[0]) if sample.shape[0] > 1 else np.array([0.0])
            ax.scatter(np.full_like(ys, x), ys, s=26, color=colour, edgecolor="k", linewidth=0.3, zorder=3)
            dots[k] = (np.full_like(ys, x), ys)
            ax.text(x, -1.0, stage["label"].replace(" ch", "ch"), ha="center", va="top", fontsize=6.5)
            if stage["kind"] == "rnn":  # the recurrent link: every hidden unit also reads last step's hidden state
                ax.add_patch(Arc((x, 0.95), 0.5, 0.35, theta1=20, theta2=160, color="0.35", linewidth=1.5, zorder=2))
                ax.text(x, 1.14, "h(t-1)", ha="center", va="bottom", fontsize=7)
            continue
        h = height(stage)
        w = 0.5
        ax.add_patch(Rectangle((x - w / 2, cy - h / 2), w, h, facecolor=colour, edgecolor="k", linewidth=0.8, zorder=3))
        if stage.get("image"):
            ih, iw = stage["image"]
            ax.text(x, cy, f"{stage['label']}\n{ih}x{iw}", ha="center", va="center", fontsize=7, zorder=4)
        else:
            ax.text(x, cy, stage["label"], ha="center", va="center", fontsize=7, zorder=4)
        boxes[k] = (x, cy, w)

    if neuron_inputs:  # one column of sampled input features instead of the group boxes
        rows = arrays[f"sample/{first['layer']}"].shape[1]
        ys = np.linspace(0.9, -0.9, rows) if rows > 1 else np.array([0.0])
        ax.scatter(np.zeros(rows), ys, s=26, color="#9ecae1", edgecolor="k", linewidth=0.3, zorder=3)
        dots[0] = (np.zeros(rows), ys)
        ax.text(0, -1.0, "inputs (sample)", ha="center", va="top", fontsize=7)

    # edges
    def right(k):
        return (boxes[k][0] + boxes[k][2] / 2, boxes[k][1]) if k in boxes else None

    def left(k):
        return (boxes[k][0] - boxes[k][2] / 2, boxes[k][1]) if k in boxes else None

    for a, b in _chain(stages):
        sb = stages[b]
        sample = arrays.get(f"sample/{sb.get('layer')}") if sb["kind"] in _UNIT_KINDS else None
        prev = 0 if (neuron_inputs and a < n_inputs) else a
        if mode == "neuron" and sample is not None and b in dots and prev in dots and sample.shape == (len(dots[b][1]), len(dots[prev][1])):
            xs0, ys0 = dots[prev]
            xs1, ys1 = dots[b]
            segs = [[(xs0[j], ys0[j]), (xs1[i], ys1[i])] for i in range(len(ys1)) for j in range(len(ys0))]
            weights = sample.reshape(-1)
            scale = np.abs(weights).max() or 1.0
            colours = [(0.84, 0.19, 0.15, 0.04 + 0.5 * abs(w) / scale) if w > 0 else (0.19, 0.39, 0.7, 0.04 + 0.5 * abs(w) / scale)
                       for w in weights]
            ax.add_collection(LineCollection(segs, colors=colours, linewidths=0.6, zorder=1))
            continue
        # block-style edge; into a dot column it fans out to the neurons
        start = right(a) or ((dots[a][0][0], 0.0) if a in dots else None)
        targets = [left(b)] if b in boxes else ([(dots[b][0][0], y) for y in dots[b][1]] if b in dots else [])
        if start is None or not targets:
            continue
        lw, style = 1.5, "-"
        if a < n_inputs:  # width of the arrow into the first layer = mean |first-layer weight| of that input group
            col = arrays.get(f"column_norm/{stages[a]['group']}")
            if col is not None and np.isfinite(col).any():
                allcols = np.concatenate([v[np.isfinite(v)] for k, v in arrays.items() if k.startswith("column_norm/")])
                lw = 0.6 + 5.0 * float(np.nanmean(col)) / (float(allcols.max()) or 1.0)
            else:
                style = "--"
        for t in targets:
            if len(targets) == 1 and abs(t[0] - start[0]) > 1.2 and abs(t[1] - start[1]) > 0.05:  # skip over the boxes in between
                bend = boxes[b][1] + (0.5 if start[1] > t[1] else -0.5) * 0 + (height(stages[b]) / 2) * (1 if start[1] > t[1] else -1)
                ax.plot([start[0], boxes[b][0], boxes[b][0]], [start[1], start[1], bend], style, color="0.35", linewidth=lw, zorder=1)
            else:
                ax.plot([start[0], t[0]], [start[1], t[1]], style, color="0.35", linewidth=lw if len(targets) == 1 else 0.5, zorder=1)

    cax.cla()
    if norm is not None:
        sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        ax.figure.colorbar(sm, cax=cax, orientation="horizontal")
        cax.set_xlabel(colour_label, fontsize=7)
        cax.tick_params(labelsize=6)
    else:
        cax.axis("off")
    kind = "block" if mode == "block" else "neuron"
    ax.set_title(f"{side} network ({kind} view)" + (f", iteration {record['iter']}" if record else ", static"), fontsize=10)


def _history(ax, run: Run, side: str, key: str, title: str, record: dict | None, floor: float | None = None) -> None:
    names = [la["name"] for la in run.meta["layers"] if la["group"] in _SIDE_GROUPS[side]]
    series = {n: [(r["iter"], r[key][n]) for r in run.records if n in r.get(key, {}) and r[key][n] > 0] for n in names}
    for name, points in series.items():
        if points:
            xs, ys = zip(*points)
            ax.plot(xs, ys, label=name, linewidth=1.0)
    if any(series.values()):
        ax.set_yscale("log")
    else:
        ax.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax.transAxes, color="0.5")
    if key == "grad_norm":
        clipped = [r["iter"] for r in run.records if r.get("clip_rate", 0) > 0]
        if clipped and any(series.values()):
            ax.plot(clipped, [ax.get_ylim()[1]] * len(clipped), "r^", markersize=5, label="clipping fired")
    if record is not None:
        ax.axvline(record["iter"], color="k", linestyle=":", linewidth=0.8)
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25)


def _warnings(run: Run, side: str, record: dict | None) -> str:
    if record is None:
        return ""
    names = {la["name"] for la in run.meta["layers"] if la["group"] in _SIDE_GROUPS[side]}
    low = [n for n, v in record.get("grad_norm", {}).items() if n in names and v < VANISHING]
    high = [n for n, v in record.get("grad_norm", {}).items() if n in names and v > EXPLODING]
    parts = ([f"vanishing: {', '.join(low)}"] if low else []) + ([f"exploding: {', '.join(high)}"] if high else [])
    return ("  WARNING " + "; ".join(parts)) if parts else ""


def draw_usage(ax_bar, ax_heat, run: Run, side: str, record: dict | None) -> None:
    share = (record or {}).get("usage_share")
    if side != "actor":
        for ax in (ax_bar, ax_heat):
            ax.axis("off")
        ax_bar.text(0.5, 0.5, "input usage is measured for the actor", ha="center", va="center", transform=ax_bar.transAxes, color="0.4", fontsize=8)
        return
    if share:
        groups = list(share)
        ax_bar.barh(groups, [share[g] for g in groups], color="#4c78a8")
        ax_bar.set_xlim(0, 1)
        for i, g in enumerate(groups):
            ax_bar.text(min(share[g] + 0.02, 0.8), i, f"{100 * share[g]:.0f}%", va="center", fontsize=8)
        ax_bar.invert_yaxis()
    else:
        ax_bar.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax_bar.transAxes, color="0.5")
    ax_bar.set_title("input usage: share of |d action / d input|", fontsize=9)
    ax_bar.tick_params(labelsize=7)
    groups = [g for g in run.meta["obs_groups"]["policy"] if "image" not in run.meta["layout"][g] and f"usage/{g}" in run.arrays]
    if groups:
        rows, grid = usage_grid(run.meta["layout"][groups[0]], run.arrays[f"usage/{groups[0]}"])
        ax_heat.imshow(grid, aspect="auto", cmap="magma")
        ax_heat.set_xticks(range(grid.shape[1]))
        ax_heat.set_xticklabels([f"t-{grid.shape[1] - 1 - i}" if i < grid.shape[1] - 1 else "t" for i in range(grid.shape[1])])
        ax_heat.set_yticks(range(len(rows)))
        ax_heat.set_yticklabels(rows, fontsize=6)
        ax_heat.set_xlabel("history frame, latest snapshot (brighter = used more)", fontsize=7)
        ax_heat.tick_params(labelsize=6)
    else:
        ax_heat.axis("off")
        ax_heat.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax_heat.transAxes, color="0.5")


def draw_static_panels(ax_norm, ax_params, ax_bar, ax_heat, run: Run, side: str) -> None:
    """What a view with no training data can show: weight norm and parameter count per layer, and how strongly each input group
    feeds the first layer (mean first-layer weight-column norm, as a share of the total)."""
    layers = [la for la in run.meta["layers"] if la["group"] in _SIDE_GROUPS[side]]
    layers.sort(key=lambda la: _RANK[la["group"]])
    names = [la["name"] for la in layers]
    for ax, title, values in (
        (ax_norm, "weight norm per layer", [float(run.arrays.get(f"weight_norm/{n}", np.nan)) for n in names]),
        (ax_params, "parameters per layer", [la.get("n_params", np.nan) for la in layers]),
    ):
        if names and np.isfinite(values).any():
            ax.barh(names, values, color="#4c78a8")
            ax.set_xscale("log" if ax is ax_params else "linear")
            ax.invert_yaxis()
        else:
            ax.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax.transAxes, color="0.5")
        ax.set_title(title + "  (static view: no gradients without a training run)" if ax is ax_norm else title, fontsize=9)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.25, axis="x")
    ax_heat.axis("off")
    ax_heat.text(0.5, 0.5, "input usage (what the actions depend on)\nneeds observations:\ntrain with --probe_every N", ha="center",
                 va="center", transform=ax_heat.transAxes, color="0.4", fontsize=8)
    groups = [g for g in run.meta["obs_groups"]["policy"] if side == "actor" and np.isfinite(run.arrays.get(f"column_norm/{g}", [np.nan])).any()]
    if groups:
        strength = {g: float(np.nanmean(run.arrays[f"column_norm/{g}"])) for g in groups}
        total = sum(strength.values()) or 1.0
        ax_bar.barh(groups, [strength[g] / total for g in groups], color="#59a14f")
        ax_bar.set_xlim(0, 1)
        ax_bar.invert_yaxis()
        ax_bar.set_title("first-layer weight share per input group", fontsize=9)
    else:
        ax_bar.axis("off")
        ax_bar.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax_bar.transAxes, color="0.5")
    ax_bar.tick_params(labelsize=7)


class Viewer:
    """The figure. ``interactive`` adds the widgets (mode, actor/critic, iteration slider, live)."""

    def __init__(self, logdir: str, mode: str = "block", side: str = "actor", iteration: int | None = None, interactive: bool = False):
        from matplotlib import pyplot as plt
        from matplotlib.gridspec import GridSpec

        self.run, self.mode, self.side, self.iteration, self.live = Run(logdir), mode, side, iteration, iteration is None
        self.interactive = interactive
        self.checked = time.strftime("%H:%M:%S")
        self.fig = plt.figure(figsize=(16, 9))
        grid = GridSpec(4, 2, figure=self.fig, width_ratios=[1.15, 1], height_ratios=[1, 1, 1.15, 0.12], hspace=0.55, wspace=0.18,
                        left=0.04, right=0.98, top=0.93, bottom=0.07 if interactive else 0.04)
        self.ax_diagram = self.fig.add_subplot(grid[0:3, 0])
        box = self.ax_diagram.get_position()
        self.ax_cbar = self.fig.add_axes([box.x0 + 0.05, box.y0 + 0.035, 0.22, 0.012])
        self.ax_grad = self.fig.add_subplot(grid[0, 1])
        self.ax_ratio = self.fig.add_subplot(grid[1, 1])
        inner = grid[2, 1].subgridspec(1, 2, width_ratios=[1, 1.3], wspace=0.35)
        self.ax_bar = self.fig.add_subplot(inner[0])
        self.ax_heat = self.fig.add_subplot(inner[1])
        if interactive:
            self._widgets(grid)
        self.draw()

    def _widgets(self, grid) -> None:
        from matplotlib.widgets import CheckButtons, RadioButtons, Slider

        self.ax_mode = self.fig.add_axes([0.005, 0.80, 0.045, 0.09])
        self.ax_side = self.fig.add_axes([0.005, 0.68, 0.045, 0.09])
        self.mode_buttons = RadioButtons(self.ax_mode, MODES, active=MODES.index(self.mode))
        self.side_buttons = RadioButtons(self.ax_side, SIDES, active=SIDES.index(self.side))
        for button in (self.mode_buttons, self.side_buttons):
            for label in button.labels:
                label.set_fontsize(7)
        self.mode_buttons.on_clicked(lambda v: self._set(mode=v))
        self.side_buttons.on_clicked(lambda v: self._set(side=v))
        self.ax_slider = self.fig.add_subplot(grid[3, 0])
        self.ax_live = self.fig.add_axes([0.52, 0.02, 0.05, 0.035])
        count = max(len(self.run.records) - 1, 1)
        self.slider = Slider(self.ax_slider, "snapshot", 0, count, valinit=count, valstep=1)
        self.slider.on_changed(self._slider)
        self.live_box = CheckButtons(self.ax_live, ["live"], [self.live])
        self.live_box.on_clicked(lambda _: self._set_live())

    def _set(self, **kw) -> None:
        self.mode, self.side = kw.get("mode", self.mode), kw.get("side", self.side)
        self.draw()
        self.fig.canvas.draw_idle()

    def _set_live(self) -> None:
        self.live = bool(self.live_box.get_status()[0])
        if self.live:  # follow the newest snapshot again, right away
            self.iteration = None
            self.draw()
            self.fig.canvas.draw_idle()

    def _slider(self, value) -> None:
        index = int(value)
        if self.run.records:
            self.iteration = self.run.records[min(index, len(self.run.records) - 1)]["iter"]
            self.live = False
            if self.live_box.get_status()[0]:  # untick "live" without running its own callback (which would turn it back on)
                self.live_box.eventson = False
                self.live_box.set_active(0)
                self.live_box.eventson = True
        self.draw()
        self.fig.canvas.draw_idle()

    def refresh(self) -> None:
        """Reload the files (live mode follows the newest snapshot)."""
        self.run.reload()
        self.checked = time.strftime("%H:%M:%S")
        if self.live:
            self.iteration = None
        if self.interactive and self.run.records:
            last = len(self.run.records) - 1
            self.slider.valmax = max(last, 1)
            self.slider.ax.set_xlim(0, self.slider.valmax)
            if self.live:  # the handle follows the newest snapshot (without running the slider's own callback)
                self.slider.eventson = False
                self.slider.set_val(last)
                self.slider.eventson = True
        self.draw()

    def tick(self) -> None:
        """One timer step. Never raises: a Tk timer whose callback raises is not rescheduled, which would freeze the window for good."""
        try:
            self.refresh()
            self.fig.canvas.draw_idle()
        except Exception as exc:  # noqa: BLE001
            print(f"[viewer] refresh failed ({type(exc).__name__}: {exc}); will retry")

    def draw(self) -> None:
        from matplotlib import pyplot as plt  # noqa: F401

        for ax in (self.ax_diagram, self.ax_grad, self.ax_ratio, self.ax_bar, self.ax_heat):
            ax.cla()
        record = self.run.pick(self.iteration)
        static = bool(self.run.meta.get("static"))
        if static:
            draw_diagram(self.ax_diagram, self.ax_cbar, self.run, self.side, self.mode, None)
            draw_static_panels(self.ax_grad, self.ax_ratio, self.ax_bar, self.ax_heat, self.run, self.side)
        elif record is None:
            self.ax_diagram.axis("off")
            self.ax_cbar.axis("off")
            self.ax_diagram.text(0.5, 0.5, "waiting for the first probe snapshot ...", ha="center", va="center", fontsize=12,
                                 transform=self.ax_diagram.transAxes, color="0.4")
            for ax in (self.ax_grad, self.ax_ratio, self.ax_bar, self.ax_heat):
                ax.axis("off")
        else:
            draw_diagram(self.ax_diagram, self.ax_cbar, self.run, self.side, self.mode, record)
            _history(self.ax_grad, self.run, self.side, "grad_norm", "gradient norm per layer (before clipping)" + _warnings(self.run, self.side, record), record)
            _history(self.ax_ratio, self.run, self.side, "update_ratio", "update ratio |dw| / |w| per update", record)
            if self.ax_grad.get_legend_handles_labels()[0]:
                self.ax_grad.legend(fontsize=5, ncol=2, loc="upper right")
            draw_usage(self.ax_bar, self.ax_heat, self.run, self.side, record)
        folder = self.run.folder.rstrip("/")
        name = os.path.basename(os.path.dirname(folder) if os.path.basename(folder) == "probe" else folder) or "run"
        if static:
            title = f"Network viewer: {name}   [static: {self.run.meta.get('source', 'no training data')}]"
        else:
            title = f"Network viewer: {name}" + (f"   iteration {record['iter']}" if record else "") + ("   [live]" if self.live else "") + f"   (checked {self.checked})"
        self.fig.suptitle(title, fontsize=10)


def render_png(logdir: str, output: str, mode: str = "block", side: str = "actor", iteration: int | None = None) -> None:
    """Draw once to a PNG (headless). Written to a temp name and renamed, so an image viewer never sees half a file."""
    from matplotlib import pyplot as plt

    viewer = Viewer(logdir, mode=mode, side=side, iteration=iteration, interactive=False)
    tmp = output + ".tmp.png"
    viewer.fig.savefig(tmp, format="png", dpi=100)
    os.replace(tmp, output)
    plt.close(viewer.fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Viewer for the training network probe.")
    parser.add_argument("--logdir", required=True, help="A run folder (the one holding probe/) or the probe folder itself.")
    parser.add_argument("--output", default=None, help="Write a PNG instead of opening a window (headless; rewritten every --interval s).")
    parser.add_argument("--once", action="store_true", help="With --output: write one PNG and exit.")
    parser.add_argument("--mode", choices=MODES, default="block")
    parser.add_argument("--side", choices=SIDES, default="actor")
    parser.add_argument("--iteration", type=int, default=None, help="Show this snapshot (default: the newest, following live).")
    parser.add_argument("--interval", type=float, default=5.0, help="Refresh interval in seconds.")
    args = parser.parse_args()
    if args.output:
        matplotlib.use("Agg")
        while True:
            try:
                render_png(args.logdir, args.output, args.mode, args.side, args.iteration)
            except FileNotFoundError as exc:
                if args.once:
                    raise SystemExit(str(exc))
                print(f"[viewer] {exc}")
            if args.once:
                return
            time.sleep(args.interval)
    from matplotlib import pyplot as plt

    viewer = Viewer(args.logdir, args.mode, args.side, args.iteration, interactive=True)
    timer = viewer.fig.canvas.new_timer(interval=int(args.interval * 1000))
    timer.add_callback(viewer.tick)
    timer.start()
    plt.show()


if __name__ == "__main__":
    main()
