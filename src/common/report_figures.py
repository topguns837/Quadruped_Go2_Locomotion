# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Figures for the project report, drawn from data already on disk (no simulator, no robot).

    python3 src/common/report_figures.py                 # all five data-driven figures into docs/images/report/
    python3 src/common/report_figures.py --only buzz     # one of: reward curriculum collapse tracking buzz

* reward / curriculum: `docs/images/report/data/iter4.csv` (the iter4 run's TensorBoard scalars, chunks stitched;
  extracted once inside the container, which has the `tensorboard` package).
* collapse: `docs/images/report/data/round2.csv` (the Round 2 run that diverged at iteration 17670).
* tracking: `logs/sim2sim_compare_20261201/iter4/seed0_{isaac,mujoco}.npz` (same commands replayed in both simulators).
* buzz: two real-robot traces from 2026-11-18 (`logs/hardware_dashboard/<run>/policy_trace.npz`).

Batched training restarts the logged episode buffers every 2000 iterations, so the logged reward and episode length dip
for ~40 iterations after each restart (documented in CLAUDE.md). `seam_mask` finds those points; they are left out of the
plots (the CSV keeps them) and a note says so in the figure.
"""

from __future__ import annotations

import argparse
import csv
import os

import matplotlib
import matplotlib.ticker  # noqa: F401
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(REPO, "docs", "images", "report")
DATA_DIR = os.path.join(OUT_DIR, "data")

# Okabe-Ito colour-blind-safe palette
BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#777777"
SIZE = (6.5, 3.5)
DPI = 300


def _style():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": DPI, "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "lines.linewidth": 1.0,
    })


# -- helpers -------------------------------------------------------------------------------------------------------
def load_csv(path: str) -> dict[str, np.ndarray]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows]) for k in rows[0]}


def seam_mask(
    episode_length: np.ndarray, window: int = 150, frac: float = 0.5, keep_first: int = 100, extend: int = 100
) -> np.ndarray:
    """True where the logged values are disturbed by a batch restart: the episode length is under `frac` of its local
    median, plus the `extend` iterations after it while the logged buffers refill. The first `keep_first` iterations
    are never masked (robots genuinely fall at the start of training)."""
    n = len(episode_length)
    med = np.array([np.nanmedian(episode_length[max(0, i - window) : i + window + 1]) for i in range(n)])
    dip = episode_length < frac * med
    dip[:keep_first] = False
    mask = np.convolve(dip.astype(float), np.ones(extend + 1))[:n] > 0  # spreads each dip forward in time
    return mask


def moving_average(x: np.ndarray, n: int, mask: np.ndarray | None = None) -> np.ndarray:
    """Trailing-window mean of `x` ignoring masked and NaN points (NaN where a window has no valid point)."""
    x = np.asarray(x, dtype=float).copy()
    if mask is not None:
        x[mask] = np.nan
    valid = np.isfinite(x)
    csum = np.concatenate([[0.0], np.cumsum(np.where(valid, x, 0.0))])
    ccount = np.concatenate([[0], np.cumsum(valid)])
    lo = np.maximum(np.arange(len(x)) - n + 1, 0)
    count = ccount[np.arange(len(x)) + 1] - ccount[lo]
    total = csum[np.arange(len(x)) + 1] - csum[lo]
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def action_spectrum(a: np.ndarray, fs: float, seg: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Mean power spectrum (Welch, Hann, 50% overlap) over the columns of `a` (T, J); returns (freq Hz, power)."""
    a = np.asarray(a, dtype=float)
    a = a - a.mean(axis=0, keepdims=True)
    seg = min(seg, len(a))
    win = np.hanning(seg)
    step = seg // 2
    acc, count = 0.0, 0
    for s in range(0, len(a) - seg + 1, step):
        f = np.fft.rfft(a[s : s + seg] * win[:, None], axis=0)
        acc = acc + (np.abs(f) ** 2).mean(axis=1)
        count += 1
    return np.fft.rfftfreq(seg, 1.0 / fs), acc / max(count, 1)


def moving_spectrum(a: np.ndarray, fs: float, width: int = 100, min_change: float = 0.03) -> tuple[np.ndarray, np.ndarray, float]:
    """Spectrum of the per-tick action change, averaged over every `width`-tick window where the robot is moving
    (mean |change| >= `min_change`), and the share of power above 0.9 x Nyquist. Falls back to the busiest window
    when none qualifies. Returns (freq, power, nyquist_share)."""
    d = np.diff(np.asarray(a, dtype=float), axis=0)
    starts = [s for s in range(0, len(d) - width + 1, width // 2) if np.abs(d[s : s + width]).mean() >= min_change]
    if not starts:
        starts = [busiest_window(a, width)]
    specs = [action_spectrum(d[s : s + width], fs, seg=width) for s in starts]
    freq = specs[0][0]
    power = np.mean([p for _, p in specs], axis=0)
    return freq, power, float(power[freq >= 0.9 * fs / 2].sum() / power.sum())


def busiest_window(a: np.ndarray, width: int) -> int:
    """Start index of the `width`-sample window where the action changes most (mean |difference| over joints)."""
    d = np.abs(np.diff(a, axis=0)).mean(axis=1)
    csum = np.concatenate([[0.0], np.cumsum(d)])
    starts = np.arange(0, len(d) - width + 1, 5)
    return int(starts[np.argmax(csum[starts + width] - csum[starts])])


def _save(fig, out: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _phase_line(ax, phase2_iter: int, label: str | None = None) -> None:
    ax.axvline(phase2_iter, color=GREY, ls="--", lw=0.9)
    if label:
        ax.text(phase2_iter + 150, ax.get_ylim()[1], label, va="top", ha="left", color=GREY, fontsize=7)


# -- figures -------------------------------------------------------------------------------------------------------
def plot_iter4_reward(s: dict, out: str, phase2_iter: int = 10000) -> None:
    _style()
    it, rew = s["iteration"], s["Train/mean_reward"]
    mask = seam_mask(s["Train/mean_episode_length"])
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot(it[~mask], rew[~mask], color=BLUE, alpha=0.25, lw=0.5, label="per iteration")
    ma = moving_average(rew, 100, mask)
    ax.plot(it, ma, color=BLUE, lw=1.6, label="100-iteration mean")
    ax.set_xlabel("training iteration")
    ax.set_ylabel("mean episode reward")
    ax.set_xlim(0, it[-1])
    ax.set_ylim(min(0, np.nanmin(rew[~mask])), np.nanmax(rew[~mask]) * 1.12)
    _phase_line(ax, phase2_iter, "phase 2: realistic disturbances,\ndifficulty re-ramped")
    ax.annotate(f"{ma[-1]:.0f}", (it[-1], ma[-1]), textcoords="offset points", xytext=(-4, 8), ha="right", color=BLUE)
    ax.legend(loc="lower right", frameon=False)
    fig.text(0.99, -0.02, "short dips at each 2000-iteration batch restart (a logging artifact) are left out",
             ha="right", va="top", fontsize=6, color=GREY)
    _save(fig, out)


def plot_iter4_curriculum(s: dict, out: str, phase2_iter: int = 10000) -> None:
    _style()
    it = s["iteration"]
    ln = s["Train/mean_episode_length"]
    mask = seam_mask(ln)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(SIZE[0], SIZE[1] + 1.0), sharex=True)
    a1.plot(it, s["Curriculum/difficulty"], color=GREEN, lw=1.5)
    a1.set_ylabel("difficulty scale (0-1)")
    a1.set_ylim(-0.03, 1.08)
    _phase_line(a1, phase2_iter, "phase 2")
    a2.plot(it[~mask], ln[~mask], color=ORANGE, alpha=0.3, lw=0.5)
    a2.plot(it, moving_average(ln, 100, mask), color=ORANGE, lw=1.5)
    a2.set_ylabel("mean episode length (steps)")
    a2.set_xlabel("training iteration")
    a2.set_xlim(0, it[-1])
    a2.axvline(phase2_iter, color=GREY, ls="--", lw=0.9)
    fig.tight_layout()
    fig.text(0.99, -0.01, "short dips at each 2000-iteration batch restart (a logging artifact) are left out",
             ha="right", va="top", fontsize=6, color=GREY)
    _save(fig, out)


def plot_round2_collapse(s: dict, out: str, zoom: int = 300) -> None:
    _style()
    it, rew = s["iteration"], s["Train/mean_reward"]
    crash = int(np.nanargmin(rew))  # the run had many negative spikes; the divergence is the largest one
    fig = plt.figure(figsize=(SIZE[0], SIZE[1] + 1.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])
    top = fig.add_subplot(gs[0, :])
    top.plot(it, rew, color=BLUE, lw=0.6)
    top.set_yscale("symlog", linthresh=100)
    top.set_ylabel("mean episode reward\n(symmetric log)")
    top.set_xlabel("training iteration")
    top.axvline(it[crash], color=RED, ls="--", lw=0.9)
    top.annotate(f"iteration {int(it[crash])}: reward {rew[crash]:.1e}", (it[crash], rew[crash]),
                 textcoords="offset points", xytext=(-8, 4), ha="right", va="center", color=RED)
    lo = max(crash - zoom, 0)
    sl = slice(lo, crash + 1)
    z = fig.add_subplot(gs[1, 0])
    z.plot(it[sl], rew[sl], color=BLUE, lw=1.0)
    z.set_yscale("symlog", linthresh=100)
    z.set_xlabel(f"last {zoom} iterations")
    z.set_ylabel("mean episode reward")
    z.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    v = s.get("Loss/value_function")
    if v is not None and np.isfinite(v[sl]).any():
        vz = fig.add_subplot(gs[1, 1])
        vz.plot(it[sl], np.maximum(v[sl], 1e-3), color=ORANGE, lw=1.0)
        vz.set_yscale("log")
        vz.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        vz.set_xlabel(f"last {zoom} iterations")
        vz.set_ylabel("value-function loss")
    fig.tight_layout()
    _save(fig, out)


def plot_isaac_vs_mujoco(isaac: dict, mujoco: dict, out: str, window_s: float = 60.0, rms: dict | None = None) -> None:
    _style()
    dt = float(isaac["dt"])
    n = min(int(window_s / dt), len(isaac["command"]), len(mujoco["command"]))
    t = np.arange(n) * dt
    cmd = isaac["command"][:n]
    rows = [("forward speed x (m/s)", 0, "lin"), ("lateral speed y (m/s)", 1, "lin"), ("yaw rate (rad/s)", 2, "ang")]
    fig, axs = plt.subplots(3, 1, figsize=(SIZE[0], SIZE[1] + 1.6), sharex=True)
    for ax, (label, k, kind) in zip(axs, rows):
        ax.plot(t, cmd[:, k], color="black", ls="--", lw=0.9, label="command")
        for tr, name, col in ((isaac, "Isaac", BLUE), (mujoco, "MuJoCo", ORANGE)):
            v = tr["lin_vel_origin_b"][:n, k] if kind == "lin" else tr["ang_vel_b"][:n, 2]
            ax.plot(t, v, color=col, lw=0.9, label=name)
        ax.set_ylabel(label)
    axs[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    axs[-1].set_xlabel("time (s)")
    if rms:
        text = "RMS tracking error, Isaac / MuJoCo (60 segments, 3 seeds):  " + ",  ".join(
            f"{k.replace('_', ' ')} {a:.3f} / {b:.3f}" for k, (a, b) in rms.items())
        fig.text(0.5, -0.01, text, ha="center", va="top", fontsize=7)
    fig.tight_layout()
    _save(fig, out)


def plot_buzz(buzz: dict, fixed: dict, out: str, seconds: float = 1.5, joints: int = 3) -> None:
    _style()
    names = ("without low-pass (buzz)", "with 5 Hz low-pass")
    fig = plt.figure(figsize=(SIZE[0] + 1.0, SIZE[1] + 1.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1])
    fs = {k: 1.0 / float(np.median(np.diff(tr["t"]))) for k, tr in (("b", buzz), ("f", fixed))}
    wb = busiest_window(buzz["raw_action"], int(seconds * fs["b"]))
    # the worst joints are the ones that move most in the buzzing window, the same joints are shown for the fixed run
    d = np.abs(np.diff(buzz["raw_action"][wb : wb + int(seconds * fs["b"])], axis=0)).mean(axis=0)
    worst = list(np.argsort(d)[::-1][:joints])
    cols = (BLUE, ORANGE, GREEN)
    axs = []
    for r, (tr, key, name) in enumerate(((buzz, "b", names[0]), (fixed, "f", names[1]))):
        w = int(seconds * fs[key])
        start = wb if key == "b" else busiest_window(tr["raw_action"], w)
        ax = fig.add_subplot(gs[r, 0], sharey=axs[0] if axs else None)
        axs.append(ax)
        tt = tr["t"][start : start + w] - tr["t"][start]
        for c, j in zip(cols, worst):
            ax.plot(tt, tr["raw_action"][start : start + w, j], color=c, lw=0.9, marker=".", ms=2)
        cmd = tr["obs"][start + w // 2, 6:9]
        ax.set_ylabel("policy action\n(joint targets, unitless)")
        ax.set_title(f"{name};  command x/y/yaw = {cmd[0]:+.2f} / {cmd[1]:+.2f} / {cmd[2]:+.2f}", loc="left", fontsize=7)
    axs[-1].set_xlabel("time (s)")
    sp = fig.add_subplot(gs[:, 1])
    for tr, key, name, col in ((buzz, "b", names[0], RED), (fixed, "f", names[1], BLUE)):
        freq, power, share = moving_spectrum(tr["raw_action"], fs[key])
        sp.semilogy(freq, power, color=col, lw=1.1, label=f"{name}: {100 * share:.0f}% of power near Nyquist")
    sp.axvline(fs["b"] / 2, color=GREY, ls=":", lw=0.9)
    sp.text(fs["b"] / 2 - 0.4, sp.get_ylim()[1], "Nyquist\n%.1f Hz" % (fs["b"] / 2), ha="right", va="top", fontsize=7, color=GREY)
    sp.set_xlabel("frequency (Hz)")
    sp.set_ylabel("power of the per-tick action change\n(averaged over the moving windows)")
    sp.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=6.5)
    fig.tight_layout()
    _save(fig, out)


# -- command line --------------------------------------------------------------------------------------------------
def _npz(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def main() -> None:
    p = argparse.ArgumentParser(description="Draw the project-report figures from data on disk.")
    p.add_argument("--only", choices=("reward", "curriculum", "collapse", "tracking", "buzz"), default=None)
    p.add_argument("--out_dir", default=OUT_DIR)
    p.add_argument("--data_dir", default=DATA_DIR)
    a = p.parse_args()
    want = lambda k: a.only in (None, k)  # noqa: E731
    out = lambda name: os.path.join(a.out_dir, name)  # noqa: E731
    if want("reward") or want("curriculum"):
        s = load_csv(os.path.join(a.data_dir, "iter4.csv"))
        if want("reward"):
            plot_iter4_reward(s, out("iter4_reward.png"))
        if want("curriculum"):
            plot_iter4_curriculum(s, out("iter4_curriculum.png"))
    if want("collapse"):
        plot_round2_collapse(load_csv(os.path.join(a.data_dir, "round2.csv")), out("round2_collapse.png"))
    if want("tracking"):
        base = os.path.join(REPO, "logs", "sim2sim_compare_20261201", "iter4")
        rms = {"lin_x": (0.049, 0.051), "lin_y": (0.049, 0.045), "ang_z": (0.195, 0.222)}
        plot_isaac_vs_mujoco(_npz(os.path.join(base, "seed0_isaac.npz")), _npz(os.path.join(base, "seed0_mujoco.npz")),
                             out("iter4_isaac_vs_mujoco.png"), rms=rms)
    if want("buzz"):
        hw = os.path.join(REPO, "logs", "hardware_dashboard")
        plot_buzz(_npz(os.path.join(hw, "2026-11-18_14-13-44", "policy_trace.npz")),
                  _npz(os.path.join(hw, "2026-11-18_15-17-03", "policy_trace.npz")), out("buzz_action_trace.png"))


if __name__ == "__main__":
    main()
