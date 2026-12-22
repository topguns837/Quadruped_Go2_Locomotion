# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Live-updating dashboard of RSL-RL training metrics.

Reads the same TensorBoard event file (`events.out.tfevents.*`) RSL-RL's OnPolicyRunner already writes
every iteration -- via tensorboard's own EventAccumulator, reused here purely as a log-file reader, not as
the TensorBoard server/UI -- and renders it as a live matplotlib window. Purely read-only with respect to
training: it never touches the training process, the environment, or the checkpoint files.

Usage (interactive window -- needs a working matplotlib GUI backend, e.g. run with the host's own
Python rather than Isaac Sim's bundled one, which has no tkinter/Qt/GTK bindings):
    python3 src/common/live_dashboard.py --logdir logs/rsl_rl/go2_with_pitch_lean_and_height_control_ppo

Usage (no GUI backend available, e.g. inside the Isaac Sim container -- saves a PNG instead, view it
with an auto-reloading image viewer like `feh --reload <interval> <path>`):
    isaaclab -p src/common/live_dashboard.py --logdir logs/rsl_rl/go2_with_pitch_lean_and_height_control_ppo \\
        --output /tmp/dashboard.png
"""

import argparse
import glob
import math
import os
import time

import matplotlib
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# (panel title, [(tag, line label), ...]) -- one subplot per entry, one line per tag.
PANELS = [
    ("Mean reward", [("Train/mean_reward", "reward")]),
    ("Mean episode length", [("Train/mean_episode_length", "length")]),
    ("Linear vel x: commanded vs actual", [
        ("Metrics/base_velocity/cmd_lin_vel_x", "commanded"),
        ("Metrics/base_velocity/actual_lin_vel_x", "actual"),
    ]),
    ("Linear vel y: commanded vs actual", [
        ("Metrics/base_velocity/cmd_lin_vel_y", "commanded"),
        ("Metrics/base_velocity/actual_lin_vel_y", "actual"),
    ]),
    ("Angular vel z: commanded vs actual", [
        ("Metrics/base_velocity/cmd_ang_vel_z", "commanded"),
        ("Metrics/base_velocity/actual_ang_vel_z", "actual"),
    ]),
    ("Pitch: commanded vs actual", [
        ("Metrics/base_velocity/cmd_pitch", "commanded"),
        ("Metrics/base_velocity/actual_pitch", "actual"),
    ]),
    ("Lean: commanded vs actual", [
        ("Metrics/base_velocity/cmd_lean", "commanded"),
        ("Metrics/base_velocity/actual_lean", "actual"),
    ]),
    ("Height: commanded vs actual", [
        ("Metrics/base_velocity/cmd_height", "commanded"),
        ("Metrics/base_velocity/actual_height", "actual"),
    ]),
    ("Velocity tracking error", [
        ("Metrics/base_velocity/error_vel_xy", "error_vel_xy"),
        ("Metrics/base_velocity/error_vel_yaw", "error_vel_yaw"),
    ]),
    # Written by src/deploy/preflight_check.py --live_plot (Joints/<joint_name> tags, one per leg joint) --
    # grouped by leg rather than by joint type so "wiggle one leg, watch one panel" reads naturally. These
    # tags never appear in training/play/hardware logdirs, so --exclude-panels is what keeps them out of
    # those dashboards (see docker/isaaclab-shell.sh) -- no auto-detection here, to avoid a startup race
    # where a panel's tags don't exist yet on the very first reload and silently never reappear.
    ("FL leg joint angles", [
        ("Joints/FL_hip_joint", "hip"),
        ("Joints/FL_thigh_joint", "thigh"),
        ("Joints/FL_calf_joint", "calf"),
    ]),
    ("FR leg joint angles", [
        ("Joints/FR_hip_joint", "hip"),
        ("Joints/FR_thigh_joint", "thigh"),
        ("Joints/FR_calf_joint", "calf"),
    ]),
    ("RL leg joint angles", [
        ("Joints/RL_hip_joint", "hip"),
        ("Joints/RL_thigh_joint", "thigh"),
        ("Joints/RL_calf_joint", "calf"),
    ]),
    ("RR leg joint angles", [
        ("Joints/RR_hip_joint", "hip"),
        ("Joints/RR_thigh_joint", "thigh"),
        ("Joints/RR_calf_joint", "calf"),
    ]),
]


def _panel(title: str) -> tuple:
    return next(p for p in PANELS if p[0] == title)


# The `training` layout: a fixed 3x3 grid, nine slots. Each slot is a list of alternatives; the first one that has data in the
# run is shown, so a flat run (no terrain levels) gets a filled panel instead of an empty chart. No joint-angle panels.
TRAINING_SLOTS = [
    [_panel("Mean reward")],
    [_panel("Mean episode length")],
    [
        ("Terrain level (mean)", [("Curriculum/terrain_levels/mean", "mean row")]),
        ("Policy action noise (std)", [("Policy/mean_noise_std", "std")]),
    ],
    [("Domain-randomisation difficulty", [("Curriculum/difficulty", "difficulty")])],
    [_panel("Linear vel x: commanded vs actual")],
    [_panel("Linear vel y: commanded vs actual")],
    [_panel("Angular vel z: commanded vs actual")],
    [_panel("Velocity tracking error")],
    [_panel("Pitch: commanded vs actual")],
]
LAYOUTS = ("all", "training")


def resolve_logdir(path: str) -> str:
    """If `path` is an experiment root (holds timestamped run subdirs), return the most recently
    modified one that actually has an events file. Otherwise return `path` unchanged."""
    if not os.path.isdir(path):
        return path
    if glob.glob(os.path.join(path, "events.out.tfevents.*")):
        return path
    run_dirs = [
        os.path.join(path, name)
        for name in os.listdir(path)
        if os.path.isdir(os.path.join(path, name))
        and glob.glob(os.path.join(path, name, "events.out.tfevents.*"))
    ]
    if not run_dirs:
        return path
    return max(run_dirs, key=os.path.getmtime)


class LiveDashboard:
    def __init__(
        self,
        logdir: str,
        max_points: int = 100,
        exclude_panels: set[str] | None = None,
        y_range_multiplier: float = 1.0,
        max_pixels: tuple[int, int] = (1850, 1000),
        layout: str = "all",
    ):
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS} (got {layout!r})")
        self.layout = layout
        self.logdir = logdir
        self.max_points = max_points
        self.y_range_multiplier = y_range_multiplier
        # size_guidance scalars=0 means "keep all points", not TensorBoard's default reservoir-sampled
        # subset -- we read the true full history each reload, then slice to the last max_points in
        # _update (below) for display, so "last N steps" always means the N most recent, not a sample
        # spread across the whole run.
        self.accumulator = EventAccumulator(logdir, size_guidance={"scalars": 0})

        exclude_panels = exclude_panels or set()
        if layout == "training":
            self.slots = TRAINING_SLOTS
            self.panels = [slot[0] for slot in self.slots]
        else:
            self.slots = None
            self.panels = [p for p in PANELS if p[0] not in exclude_panels]

        # Grid sized to fit exactly however many panels remain after exclusion (e.g. 9 -> 3x3, 6 -> 3x2),
        # rather than a hardcoded 3x3 that leaves blank cells whenever panels are excluded. For the default
        # (no exclusions, 9 panels) this computes to the same 3x3 as before -- unchanged behavior.
        n = len(self.panels)
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
        fig_w, fig_h = cols * 16 / 3, rows * 10 / 3
        # Saved PNG must fit on a 1920x1080 screen at 1:1: a 4x4 grid at matplotlib's default 100 dpi is
        # 2133x1333 px, so an image viewer (feh) shows it larger than the screen and the legends/axes at the
        # edges fall off. Lower the dpi just enough to fit (never raise it above 100).
        dpi = min(100.0, max_pixels[0] / fig_w, max_pixels[1] / fig_h)
        self.fig, axes = plt.subplots(rows, cols, figsize=(fig_w, fig_h), dpi=dpi)
        self.fig.canvas.manager.set_window_title(f"Live training dashboard -- {logdir}")
        self.axes = [axes] if n == 1 else axes.flatten()
        self.lines: dict[str, dict[str, plt.Line2D]] = {}

        for ax, (title, tags) in zip(self.axes, self.panels):
            self._setup_axis(ax, title, tags)
        self.fig.tight_layout()

    def _setup_axis(self, ax, title: str, tags) -> None:
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("step")
        self.lines[title] = {}
        for tag, label in tags:
            (line,) = ax.plot([], [], label=label)
            self.lines[title][tag] = line
        if len(tags) > 1:
            ax.legend(fontsize=8)

    def _choose_alternatives(self, available: set) -> None:
        """``training`` layout: per slot, show the first alternative that has data (the first one while nothing has data yet)."""
        for i, slot in enumerate(self.slots):
            chosen = next((p for p in slot if any(tag in available for tag, _ in p[1])), slot[0])
            if chosen[0] != self.panels[i][0]:
                self.lines.pop(self.panels[i][0], None)
                self.panels[i] = chosen
                self.axes[i].clear()
                self._setup_axis(self.axes[i], *chosen)

    def _update(self, _frame):
        self.accumulator.Reload()
        available = set(self.accumulator.Tags().get("scalars", []))
        if self.slots is not None:
            self._choose_alternatives(available)

        for ax, (title, tags) in zip(self.axes, self.panels):
            changed = False
            all_values: list[float] = []
            for tag, _label in tags:
                if tag not in available:
                    continue
                events = self.accumulator.Scalars(tag)[-self.max_points :]
                steps = [e.step for e in events]
                values = [e.value for e in events]
                self.lines[title][tag].set_data(steps, values)
                all_values.extend(values)
                changed = True
            if changed:
                ax.relim()
                ax.autoscale_view()
                if self.y_range_multiplier != 1.0 and all_values:
                    # Computed fresh from this frame's actual data every time -- NOT from ax.get_ylim(),
                    # which would already reflect the *previous* frame's multiplied range and compound the
                    # multiplier every redraw (verified directly: after ~20 redraw cycles at multiplier=2.0,
                    # a true ~1.0 range had exploded to ~30000, i.e. roughly 2^20 -- exactly this bug).
                    data_lo, data_hi = min(all_values), max(all_values)
                    center = (data_lo + data_hi) / 2
                    half_range = max((data_hi - data_lo) / 2, 1e-6) * self.y_range_multiplier
                    ax.set_ylim(center - half_range, center + half_range)

        # __init__'s tight_layout() ran against empty axes (default 0..1 ticks, e.g. "0.0", "0.2") and is
        # never enough once real data arrives: a reward panel spanning -4000..638, or any panel whose
        # values reach into the millions (e.g. an unclamped reward outlier), produces tick labels several
        # characters wider than what that one-time layout planned for. The plot area never shrinks to make
        # room, so wide tick labels bleed past the subplot boundary into neighboring panels or off the
        # figure edge -- "the graph overflows the image." Re-running this every frame keeps the margins
        # sized to whatever the current tick labels actually need. Cheap enough at typical --interval
        # (0.5-1s) for a 13-panel grid; skip it if dashboard redraws ever become visibly sluggish.
        self.fig.tight_layout()

        return [line for panel in self.lines.values() for line in panel.values()]

    def run(self, interval_ms: int, output_path: str | None = None):
        if output_path is not None:
            # No working interactive matplotlib backend in this environment (e.g. Isaac Sim's bundled
            # Python has no tkinter/Qt/GTK bindings) -- periodically re-render and save to a PNG instead,
            # viewed externally with an auto-reloading image viewer (e.g. `feh --reload <interval> <path>`),
            # a plain apt-installed binary with no Python-side GUI-toolkit entanglement.
            frame = 0
            print(f"[INFO] No interactive window -- saving to {output_path} every {interval_ms / 1000:.1f}s")
            try:
                while True:
                    self._update(frame)
                    # Write to a temp file and rename it over the target: savefig() straight onto output_path
                    # truncates and rewrites the file in place, and feh memory-maps the image, so a truncation
                    # while it is mapped (e.g. a second dashboard on the same PNG) kills it with a bus error.
                    # os.replace is atomic, so a viewer always sees a complete file and keeps its old inode.
                    tmp_path = f"{output_path}.{os.getpid()}.tmp"
                    self.fig.savefig(tmp_path, format="png")
                    os.replace(tmp_path, output_path)
                    frame += 1
                    time.sleep(interval_ms / 1000)
            except KeyboardInterrupt:
                pass
        else:
            # Kept as an attribute so the animation object isn't garbage-collected mid-run (a common
            # FuncAnimation footgun -- it silently stops updating if the reference is dropped).
            self._anim = animation.FuncAnimation(
                self.fig, self._update, interval=interval_ms, cache_frame_data=False
            )
            plt.show()


def main():
    parser = argparse.ArgumentParser(description="Live-updating dashboard of RSL-RL training metrics.")
    parser.add_argument(
        "--logdir",
        type=str,
        required=True,
        help=(
            "Either a specific run directory (contains events.out.tfevents.*), or an experiment root "
            "(e.g. logs/rsl_rl/<experiment_name>) -- in which case the most recently modified run is used."
        ),
    )
    parser.add_argument("--interval", type=float, default=0.5, help="Refresh interval in seconds.")
    parser.add_argument(
        "--max-points",
        type=int,
        default=100,
        help="Show only the most recent N logged steps per line, instead of the full training history.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "If set, instead of opening an interactive window, periodically save the dashboard as a PNG "
            "to this path -- for environments without a working matplotlib GUI backend (e.g. Isaac Sim's "
            "bundled Python, which has no tkinter/Qt/GTK bindings). View the file with an auto-reloading "
            "image viewer, e.g. `feh --reload <interval> <path>`."
        ),
    )
    parser.add_argument(
        "--exclude-panels",
        type=str,
        default=None,
        help='Comma-separated panel titles to skip, e.g. "Mean reward,Mean episode length" (must match '
        "PANELS titles exactly). Default: show every panel that has data, same as before this flag existed.",
    )
    parser.add_argument(
        "--layout",
        choices=LAYOUTS,
        default="all",
        help="all: every panel in PANELS (joint-angle panels too; what deploy and play use). training: a fixed 3x3 grid for "
        "a training run (reward, episode length, terrain level, DR difficulty, velocity tracking, pitch), no joint panels, "
        "and a panel without data in this run is swapped for one that has.",
    )
    parser.add_argument(
        "--y-range-multiplier",
        type=float,
        default=1.0,
        help="After auto-fitting each panel's y-axis tightly to its data, expand the visible range by this "
        "factor around the center (e.g. 2.0 doubles it). Default 1.0 leaves the tight auto-fit unchanged.",
    )
    args = parser.parse_args()

    if args.output is not None:
        # Force the plain rasterizing backend explicitly. Without this, matplotlib's automatic backend
        # selection picks whatever interactive toolkit is importable (e.g. PyQt5, if installed) as soon as
        # a figure is created below -- regardless of whether we ever call plt.show() -- and in this
        # container that Qt backend crashes on missing system XCB dependencies before we ever reach the
        # savefig() loop. Agg has no such dependency; it's the same backend that was already working fine
        # for rendering before PyQt5 was ever installed.
        matplotlib.use("Agg")

    logdir = resolve_logdir(args.logdir)
    print(f"[INFO] Watching: {logdir}")

    exclude_panels = set(p.strip() for p in args.exclude_panels.split(",")) if args.exclude_panels else None
    dashboard = LiveDashboard(
        logdir,
        max_points=args.max_points,
        exclude_panels=exclude_panels,
        y_range_multiplier=args.y_range_multiplier,
        layout=args.layout,
    )
    dashboard.run(interval_ms=int(args.interval * 1000), output_path=args.output)


if __name__ == "__main__":
    main()
