# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pictures of the terrain height fields (terrains/height_fields.py). Host python: numpy + matplotlib, no Isaac Sim.

    python3 src/env/tools/preview_terrain.py                       # every type at difficulty 0, 0.5, 1 -> PNGs + contact sheet
    python3 src/env/tools/preview_terrain.py --type steps --difficulty 1.0 --seed 3 --out /tmp/terrain

Per type and difficulty: a lit 3D view, a top view (colour = height, red up, blue down; heights drawn --exaggeration times taller so 3 cm is
visible; the dashed square is the spawn pad (``tile.pad_m``)) and a side view at true scale with a Go2 drawn next to it. ``all_types.png`` is
every type at the hardest difficulty.
"""

import argparse
import importlib.util
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "height_fields", os.path.join(_HERE, "..", "quadruped_go2_locomotion", "terrains", "height_fields.py")
)
hf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hf)
_spec_tc = importlib.util.spec_from_file_location(
    "terrain_config", os.path.join(_HERE, "..", "quadruped_go2_locomotion", "terrains", "terrain_config.py")
)
tc = importlib.util.module_from_spec(_spec_tc)
sys.modules["terrain_config"] = tc
_spec_tc.loader.exec_module(tc)

DEFAULT_OUT = os.path.join(_HERE, "..", "..", "..", "logs", "perception_check", "terrain_preview")
DIFFICULTIES = (0.0, 0.5, 1.0)
CMAP = "coolwarm"


TERRAIN_FILE = tc.DEFAULT_PATH
"""Limits come from this terrain file, so the pictures show what training gets (``--terrain_config none`` = code defaults)."""


PAD_M = hf.PAD_M
"""Side of the spawn pad drawn and used for the tiles: from the terrain file's ``tile.pad_m`` when there is one."""


def tile(name: str, difficulty: float, seed: int, size_m: float, scale: float, **options) -> np.ndarray:
    if TERRAIN_FILE and not options:
        column = next((c for c in tc.load(TERRAIN_FILE).columns if c.shape == name), None)
        if column is not None:
            return tc.make_tile(column, difficulty, size_m, scale, np.random.default_rng(seed), pad_m=PAD_M)
    return hf.TERRAINS[name](difficulty, size_m, scale, np.random.default_rng(seed), pad_m=PAD_M, **options)


def _limit(fields) -> float:
    return max(0.05, max(float(np.max(np.abs(f))) for f in fields))


def _heatmap(ax, z, size_m, limit):
    half = size_m / 2
    image = ax.imshow(
        z.T, origin="lower", extent=(-half, half, -half, half), cmap=CMAP, vmin=-limit, vmax=limit, interpolation="nearest"
    )
    pad = PAD_M / 2
    ax.plot([-pad, pad, pad, -pad, -pad], [-pad, -pad, pad, pad, -pad], "k--", lw=0.8)
    ax.set_aspect("equal")
    return image


GO2_LENGTH_M, GO2_HEIGHT_M = 0.70, 0.34
"""Rough body size of a standing Go2, drawn to scale next to the cross-section."""


def _shaded(z: np.ndarray, exaggeration: float):
    from matplotlib import cm
    from matplotlib.colors import LightSource

    limit = max(float(np.max(np.abs(z))), 0.03)
    colours = cm.coolwarm((z + limit) / (2 * limit))
    colours[z <= -0.08] = (0.05, 0.05, 0.25, 1.0)  # holes and deep dips: dark, so a gap reads as a hole from above
    shade = LightSource(azdeg=300, altdeg=40).shade_rgb(colours[..., :3], z * exaggeration, vert_exag=1.0, blend_mode="soft")
    return shade


def _surface(ax, z, size_m, scale, exaggeration):
    half = size_m / 2
    c = (np.arange(z.shape[0]) + 0.5) * scale - half
    xx, yy = np.meshgrid(c, c, indexing="ij")
    ax.plot_surface(
        xx, yy, z * exaggeration, facecolors=_shaded(z, exaggeration), rstride=1, cstride=1, linewidth=0,
        antialiased=False, shade=False,
    )
    pad = PAD_M / 2
    ax.plot([-pad, pad, pad, -pad, -pad], [-pad, -pad, pad, pad, -pad], [0.0] * 5, "k--", lw=1.0)
    ax.set_box_aspect((1, 1, 0.22))
    ax.set_zlim(-0.3 * exaggeration, 0.5 * exaggeration)
    ax.view_init(elev=38, azim=-58)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zticks([])


def _section(ax, z, size_m, scale):
    """Height along x through the most eventful row, outward from the pad, with a Go2 drawn to scale."""
    n = z.shape[0]
    row = int(np.argmax(np.abs(np.diff(z, axis=0)).sum(axis=0)))
    x = (np.arange(n) + 0.5) * scale - size_m / 2
    line = z[:, row]
    ax.fill_between(x, line, -0.4, step="mid", color="0.55")
    ax.step(x, line, where="mid", color="k", lw=1.2)
    px = -PAD_M / 2 - 0.2
    ax.add_patch(plt.Rectangle((px - GO2_LENGTH_M, 0.0), GO2_LENGTH_M, GO2_HEIGHT_M, fc="tab:orange", ec="k", alpha=0.85))
    ax.text(px - GO2_LENGTH_M / 2, GO2_HEIGHT_M + 0.03, "Go2", ha="center", fontsize=8)
    ax.set_xlim(-size_m / 2, size_m / 2)
    ax.set_ylim(-0.4, 0.7)
    ax.set_aspect("equal")
    ax.axvspan(-PAD_M / 2, PAD_M / 2, color="tab:blue", alpha=0.12)
    ax.set_xlabel(f"x (m), side view at y = {(row + 0.5) * scale - size_m / 2:+.2f} m, same scale on both axes")
    ax.set_ylabel("height (m)")
    ax.grid(alpha=0.3)


def figure_for(name: str, seed: int, size_m: float, scale: float, difficulties=DIFFICULTIES, exaggeration=3.0):
    """Per difficulty: a shaded 3D view (heights x ``exaggeration``) and a to-scale side view with a Go2."""
    fig = plt.figure(figsize=(18, 4.6 * len(difficulties)))
    for i, d in enumerate(difficulties):
        z = tile(name, d, seed, size_m, scale)
        ax3 = fig.add_subplot(len(difficulties), 3, 3 * i + 1, projection="3d")
        _surface(ax3, z, size_m, scale, exaggeration)
        ax3.set_title(f"{name}, difficulty {d:g}: {z.min() * 100:+.0f} to {z.max() * 100:+.0f} cm (height x{exaggeration:g} here)")
        top = fig.add_subplot(len(difficulties), 3, 3 * i + 2)
        top.imshow(
            _shaded(z, 1.0).transpose(1, 0, 2), origin="lower", extent=(-size_m / 2, size_m / 2, -size_m / 2, size_m / 2)
        )
        top.plot([-PAD_M / 2, PAD_M / 2, PAD_M / 2, -PAD_M / 2, -PAD_M / 2], [-PAD_M / 2, -PAD_M / 2, PAD_M / 2, PAD_M / 2, -PAD_M / 2], "k--", lw=0.8)
        top.set_title("top view (blue = down, red = up, dark = 8 cm or deeper)", fontsize=9)
        top.set_aspect("equal")
        _section(fig.add_subplot(len(difficulties), 3, 3 * i + 3), z, size_m, scale)
    fig.tight_layout()
    return fig


def contact_sheet(seed: int, size_m: float, scale: float, difficulties=DIFFICULTIES, exaggeration=3.0):
    """Every type, shaded 3D, at the hardest difficulty asked for."""
    names = list(hf.TERRAINS)
    d = difficulties[-1]
    cols = 2
    rows = (len(names) + cols - 1) // cols
    fig = plt.figure(figsize=(7 * cols, 5 * rows))
    for i, name in enumerate(names):
        z = tile(name, d, seed, size_m, scale)
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        _surface(ax, z, size_m, scale, exaggeration)
        ax.set_title(f"{name}, difficulty {d:g} ({z.min() * 100:+.0f} to {z.max() * 100:+.0f} cm, height x{exaggeration:g})", fontsize=10)
    fig.tight_layout()
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--type", choices=sorted(hf.TERRAINS), help="one type only (default: all)")
    ap.add_argument("--difficulty", type=float, help="one difficulty only (default: 0, 0.5, 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=float, default=8.0, help="tile size (m)")
    ap.add_argument("--scale", type=float, default=0.05, help="cell size (m)")
    ap.add_argument("--exaggeration", type=float, default=3.0, help="height scale in the 3D views")
    ap.add_argument("--terrain_config", default=tc.DEFAULT_PATH, help="terrain.yaml for the limits, or 'none' for the code defaults")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output folder")
    args = ap.parse_args(argv)
    global TERRAIN_FILE, PAD_M
    TERRAIN_FILE = None if args.terrain_config.lower() == "none" else args.terrain_config
    PAD_M = tc.load(TERRAIN_FILE).pad_m if TERRAIN_FILE else hf.PAD_M
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    difficulties = DIFFICULTIES if args.difficulty is None else (args.difficulty,)
    written = []
    for name in [args.type] if args.type else list(hf.TERRAINS):
        path = os.path.join(out, f"{name}.png")
        fig = figure_for(name, args.seed, args.size, args.scale, difficulties, args.exaggeration)
        fig.savefig(path, dpi=70)
        plt.close(fig)
        written.append(path)
    if not args.type:
        path = os.path.join(out, "all_types.png")
        fig = contact_sheet(args.seed, args.size, args.scale, difficulties, args.exaggeration)
        fig.savefig(path, dpi=70)
        plt.close(fig)
        written.append(path)
    print("\n".join(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
