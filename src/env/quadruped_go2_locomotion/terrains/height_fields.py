# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain tiles as plain height fields (numpy only, no Isaac Sim).

Every shape is a function ``f(difficulty, size_m, horizontal_scale, rng, **options) -> heights`` where ``heights`` is a
``(n, n)`` array in metres, ``n = round(size_m / horizontal_scale)``, row index along x and column index along y, and
``difficulty`` runs from 0 (easiest) to 1 (hardest). The registry ``TERRAINS`` maps the type name to its function.

Rules every tile follows, so tiles can sit side by side and a robot can be dropped anywhere on the pad:

* the central square ``|x|, |y| <= pad_m / 2`` (default 2 m) is exactly 0 (the spawn pad, flat on every type);
* the outermost row and column of cells is exactly 0 (tiles meet at the same height);
* shapes reach the edge by their own profile (up then down, or a fade), never by a short ramp that would turn a tall
  step into a cliff.

Isaac Lab only sees these through the wrappers added later; keeping the maths here means it runs and is tested on the host
and the same arrays can be exported to MuJoCo.
"""

from __future__ import annotations

import math

import numpy as np

PAD_M = 2.0
"""Default side of the flat spawn pad at the tile centre (m); every shape takes ``pad_m`` to change it."""
PAD_HALF_M = PAD_M / 2
"""Half of the default pad (m)."""
FADE_M = 0.5
"""Length over which noise and hills fade in from the pad and out to the edge (m)."""
SLOPE_MAX = 0.30
"""Steepest smooth slope and the limit on a hill's local slope (rise over run)."""
ROUGH_SLOPE_MAX = 0.25
STEP_HEIGHT_M = (0.03, 0.12)
STEP_DEPTH_M = (0.25, 0.45)
STEP_COUNT_MAX = 4
STEP_LEAD_M = 0.10
"""Flat run between the pad and the first riser (m)."""
BLOCK_HEIGHT_M = (0.03, 0.12)
BLOCK_WIDTH_M = (0.4, 1.2)
GAP_WIDTH_M = (0.05, 0.25)
GAP_DEPTH_M = (0.10, 0.30)
TRENCH_LENGTH_M = (0.8, 3.0)
PIT_SIZE_M = (0.15, 0.40)
GAP_CLEARANCE_M = 0.40
"""Solid ground kept between gaps, and between a gap and the pad or the border (m)."""
HILL_HEIGHT_M = 0.40
ROUGH_HIGHS_M = 0.16
ROUGH_BUMPS_M = 0.06
ROUGH_HILL_BUMPS_M = 0.04
SLOPE_BUMPS_M = 0.04


def _lerp(lo: float, hi: float, t: float) -> float:
    return lo + (hi - lo) * t


def _rng(rng) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def _cells(size_m: float, horizontal_scale: float) -> int:
    return int(round(size_m / horizontal_scale))


def _coords(n: int, horizontal_scale: float):
    """Cell-centre x and y (m) as (n, n) arrays, origin at the tile centre."""
    c = (np.arange(n) + 0.5) * horizontal_scale - n * horizontal_scale / 2
    return np.meshgrid(c, c, indexing="ij")


def _reach(n: int, horizontal_scale: float) -> np.ndarray:
    """Chebyshev distance of every cell centre from the tile centre (m): square rings around the pad."""
    x, y = _coords(n, horizontal_scale)
    return np.maximum(np.abs(x), np.abs(y))


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fade_window(n: int, horizontal_scale: float, fade_m: float = FADE_M, pad_m: float = PAD_M) -> np.ndarray:
    """0 on the pad and on the outermost cells, 1 in between, smooth over ``fade_m`` at both ends."""
    reach = _reach(n, horizontal_scale)
    half = n * horizontal_scale / 2
    inner = _smoothstep((reach - pad_m / 2) / fade_m)
    outer = _smoothstep((half - horizontal_scale - reach) / fade_m)
    return inner * outer


def force_center_pad(z: np.ndarray, horizontal_scale: float, pad_m: float = PAD_M) -> np.ndarray:
    """Set the spawn pad to exactly 0 (in place) and return the array."""
    z[_reach(z.shape[0], horizontal_scale) <= pad_m / 2] = 0.0
    return z


def _zero_border(z: np.ndarray) -> np.ndarray:
    z[0, :] = z[-1, :] = z[:, 0] = z[:, -1] = 0.0
    return z


def value_noise(n: int, cell_cells: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth random field in [-1, 1]: random values on a coarse grid, interpolated with a smoothstep."""
    k = int(math.ceil((n - 1) / cell_cells)) + 2
    grid = rng.uniform(-1.0, 1.0, size=(k, k))
    pos = np.arange(n) / cell_cells
    i0 = np.floor(pos).astype(int)
    t = _smoothstep(pos - i0)
    rows = grid[i0] * (1 - t)[:, None] + grid[i0 + 1] * t[:, None]  # (n, k)
    return rows[:, i0] * (1 - t)[None, :] + rows[:, i0 + 1] * t[None, :]


def bump_layer(n: int, peak_to_peak: float, block_cells: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random bumps constant over ``block_cells`` squares, spanning at most ``peak_to_peak`` metres."""
    k = int(math.ceil(n / block_cells))
    coarse = rng.uniform(-0.5, 0.5, size=(k, k)) * peak_to_peak
    return np.kron(coarse, np.ones((block_cells, block_cells)))[:n, :n]


def clamp_local_slope(z: np.ndarray, max_slope: float, horizontal_scale: float) -> np.ndarray:
    """Scale the whole field down, if needed, so no neighbouring cells differ by more than ``max_slope``."""
    steepest = max(np.max(np.abs(np.diff(z, axis=0))), np.max(np.abs(np.diff(z, axis=1)))) / horizontal_scale
    if steepest <= max_slope:
        return z
    return z * (max_slope / steepest)


def _lipschitz_upper(z: np.ndarray, step: float) -> np.ndarray:
    """The tallest field at or below ``z`` whose neighbouring cells differ by at most ``step`` (shaves peaks to cones).

    ``min over u of z(u) + step * |x - u|_1``, done as four exact 1-D sweeps (a running minimum along each axis, both ways).
    """
    out = z.copy()
    for axis in (0, 1):
        ramp = step * np.arange(out.shape[axis])
        shape = [1, 1]
        shape[axis] = -1
        ramp = ramp.reshape(shape)
        out = np.minimum.accumulate(out - ramp, axis=axis) + ramp  # best of the cells before, climbing at ``step`` per cell
        flipped = np.flip(out, axis)
        out = np.flip(np.minimum.accumulate(flipped - ramp, axis=axis) + ramp, axis)  # and of the cells after
    return out


def limit_local_slope(z: np.ndarray, max_slope: float, horizontal_scale: float) -> np.ndarray:
    """Make no two neighbouring cells differ by more than ``max_slope``, changing only the too-steep spots.

    Unlike ``clamp_local_slope`` (one scale for the whole field, which flattens everything when one place is steep) peaks
    are cut to a cone and pits filled to a cone at the limit while gentle ground stays exactly as it was.
    """
    step = max_slope * horizontal_scale
    return -_lipschitz_upper(-_lipschitz_upper(z, step), step)


def _ring_profile(reach: np.ndarray, half: float, horizontal_scale: float, pad_m: float = PAD_M):
    """Distance walked out from the pad edge (m), clipped to 0 on the pad, and the length available to the profile."""
    return reach - pad_m / 2, half - pad_m / 2 - horizontal_scale


# --------------------------------------------------------------------------------------------------------------------
# Shapes
# --------------------------------------------------------------------------------------------------------------------


def flat(difficulty, size_m=8.0, horizontal_scale=0.05, rng=None, pad_m=PAD_M) -> np.ndarray:
    """Zeros at every difficulty."""
    n = _cells(size_m, horizontal_scale)
    return np.zeros((n, n))


def rough_two_scale(
    difficulty, size_m=8.0, horizontal_scale=0.05, rng=None, highs_m=ROUGH_HIGHS_M, bumps_m=ROUGH_BUMPS_M,
    pad_m=PAD_M,
) -> np.ndarray:
    """Slow highs and lows about 0.8 m apart (up to 16 cm) under fine bumps (up to 6 cm), both growing with difficulty."""
    rng = _rng(rng)
    n = _cells(size_m, horizontal_scale)
    highs = value_noise(n, 0.8 / horizontal_scale, rng) * (highs_m / 2) * difficulty
    bumps = bump_layer(n, bumps_m * difficulty, max(1, round(0.1 / horizontal_scale)), rng)
    z = (highs + bumps) * fade_window(n, horizontal_scale, pad_m=pad_m)
    return _zero_border(force_center_pad(z, horizontal_scale, pad_m))


def _slope_factor(p: float) -> float:
    """Steepest slope of ``exp(-t**p)`` in units of amplitude / sigma: max over t of ``p t**(p-1) exp(-t**p)``."""
    t = np.linspace(1e-4, 4.0, 4000)
    return float(np.max(p * t ** (p - 1) * np.exp(-(t**p))))


DUNE_KINDS = {
    # name: (weight, exponent p, anisotropy range (long side / short side), skew range)
    "rounded": (3.0, 2.0, (1.0, 1.4), (0.0, 0.15)),
    "pointy": (2.0, 1.0, (1.0, 1.4), (0.0, 0.15)),
    "tapered": (3.0, 2.0, (1.2, 2.0), (0.3, 0.7)),  # steep on one side, long gentle tail on the other
    "ridge": (2.0, 1.6, (2.0, 4.0), (0.0, 0.3)),
    "mesa": (1.0, 4.0, (1.0, 1.6), (0.0, 0.2)),
}
_KIND_NAMES = tuple(DUNE_KINDS)
_KIND_WEIGHTS = np.array([DUNE_KINDS[k][0] for k in _KIND_NAMES]) / sum(DUNE_KINDS[k][0] for k in _KIND_NAMES)
_SLOPE_FACTOR = {k: _slope_factor(DUNE_KINDS[k][1]) for k in _KIND_NAMES}
DUNE_COUNT = 28
"""Dunes in a tile at difficulty 1 (a few fewer, and smaller, on easier rows)."""
DUNE_SLOPE_SHARE = (0.45, 1.0)
"""Each dune's own steepest face is this share of ``max_slope``, drawn per dune, so slope varies from dune to dune."""


def _dune(x, y, cx, cy, sigma_u, sigma_v, theta, p, skew) -> np.ndarray:
    """One unit-height bump ``exp(-r**p)``: ``p`` 1 pointy, 2 rounded, 4 flat-topped; ``sigma_u > sigma_v`` makes a ridge along
    ``theta``; ``skew`` makes the +u side steeper (by 1 + skew) and the -u side gentler (by 1 - skew)."""
    dx, dy = x - cx, y - cy
    c, s_ = math.cos(theta), math.sin(theta)
    du = (c * dx + s_ * dy) / sigma_u
    dv = (-s_ * dx + c * dy) / sigma_v
    du = np.where(du > 0, du * (1.0 + skew), du * (1.0 - skew))
    return np.exp(-np.hypot(du, dv) ** p)


def hills_valleys(
    difficulty, size_m=8.0, horizontal_scale=0.05, rng=None, height_m=HILL_HEIGHT_M, max_slope=SLOPE_MAX, bumps_m=0.0,
    pad_m=PAD_M, n_dunes=DUNE_COUNT,
) -> np.ndarray:
    """Dune-like ground: many overlapping hills and valleys of different shapes, slope never above ``max_slope``.

    Each dune is one of five kinds (rounded, pointy, tapered with a steep side and a long tail, ridge, flat-topped), at its
    own angle, size and steepness: a dune's width is set so that its own steepest face is 45-100% of ``max_slope``, so some
    faces are near the limit and others gentle, and wide dunes carry the bigger heights. ``height_m`` is the tallest single dune,
    ``n_dunes`` the count at difficulty 1. A tile keeps its layout as difficulty rises (dunes grow and more of them appear).
    Where overlapping dunes would be steeper than ``max_slope`` only those spots are shaved (``limit_local_slope``).

    ``bumps_m`` > 0 puts a fine bump layer (peak to peak ``bumps_m * difficulty``) on top, as ``rough_slope`` does on a slope;
    the slope limit is for the dunes underneath, not the bumps. 0 is the smooth version.
    """
    rng = _rng(rng)
    n = _cells(size_m, horizontal_scale)
    half = size_m / 2
    most = max(3, int(n_dunes))
    # draw the full set every time so a tile keeps its layout as difficulty rises
    centres = rng.uniform(-half + 0.3, half - 0.3, size=(most, 2))
    kind_idx = rng.choice(len(_KIND_NAMES), size=most, p=_KIND_WEIGHTS)
    theta = rng.uniform(0.0, math.pi, size=most)
    aim = rng.uniform(*DUNE_SLOPE_SHARE, size=most) * max_slope
    amp = rng.uniform(0.12, 1.0, size=most) ** 1.6 * height_m * rng.choice([-1.0, 1.0], size=most)  # mostly small, a few tall
    # a dune near the pad or the edge is lower (the ground there has to come back to 0 within ``max_slope``)
    cx_reach = np.max(np.abs(centres), axis=1)
    room = np.clip(np.minimum(cx_reach - pad_m / 2, size_m / 2 - cx_reach), 0.0, None)
    amp = np.sign(amp) * np.minimum(np.abs(amp), 0.6 * max_slope * (room + 0.5))
    shape_u = rng.uniform(size=most)
    shape_s = rng.uniform(size=most)
    dunes = []
    for i in range(most):
        _, p, aniso, skew_rng = DUNE_KINDS[_KIND_NAMES[kind_idx[i]]]
        skew = _lerp(*skew_rng, shape_s[i])
        sigma_v = abs(amp[i]) * _SLOPE_FACTOR[_KIND_NAMES[kind_idx[i]]] * (1.0 + skew) / aim[i]  # steepest face = aim
        sigma_v = float(np.clip(sigma_v, 0.3, 1.5))  # a dune wider than 3 m would be a ramp
        dunes.append((centres[i, 0], centres[i, 1], min(sigma_v * _lerp(*aniso, shape_u[i]), 3.0), sigma_v, theta[i], p, skew, amp[i]))
    x, y = _coords(n, horizontal_scale)
    window = fade_window(n, horizontal_scale, fade_m=1.0, pad_m=pad_m)
    level = difficulty
    count = min(most, 3 + int(math.floor((most - 3) * level + 0.5)))
    z = np.zeros((n, n))
    for cx, cy, su, sv, th, p, skew, a in dunes[:count]:
        z += a * level * _dune(x, y, cx, cy, su, sv, th, p, skew)
    # Ease the dunes to 0 over 1 m from the pad and from the tile edge. The ground may not rise faster than the limit away from
    # them (a cone, which also keeps the pinned pad cells from being pulled by the limiter); where the field is still too steep
    # (two dunes side by side) the limiter below cuts just that spot.
    z *= fade_window(n, horizontal_scale, fade_m=1.0, pad_m=pad_m)
    reach = _reach(n, horizontal_scale)
    cone = 0.9 * max_slope * np.clip(np.minimum(reach - pad_m / 2, size_m / 2 - horizontal_scale - reach), 0.0, None)
    z = np.clip(z, -cone, cone)
    z = limit_local_slope(z, max_slope * 0.999, horizontal_scale)
    z = _zero_border(force_center_pad(z, horizontal_scale, pad_m))
    steepest = max(np.max(np.abs(np.diff(z, axis=0))), np.max(np.abs(np.diff(z, axis=1)))) / horizontal_scale
    if steepest > max_slope:  # float rounding or the pad/border forcing: a guarantee, not the normal path
        z = clamp_local_slope(z, max_slope, horizontal_scale)
        if steepest > 1.05 * max_slope:
            print(f"[terrain] hills_valleys: slope {steepest:.2f} scaled to max_slope={max_slope}")
    if bumps_m > 0:  # on top of the limited dunes, like rough_slope: the limit is for the dunes, bumps are steep by nature
        z = z + bump_layer(n, bumps_m * difficulty, max(1, round(0.1 / horizontal_scale)), rng) * window
        z = _zero_border(force_center_pad(z, horizontal_scale, pad_m))
    return z


def rough_hills_valleys(
    difficulty, size_m=8.0, horizontal_scale=0.05, rng=None, height_m=HILL_HEIGHT_M, max_slope=SLOPE_MAX,
    bumps_m=ROUGH_HILL_BUMPS_M, pad_m=PAD_M, n_dunes=DUNE_COUNT,
) -> np.ndarray:
    """``hills_valleys`` with fine bumps (up to 4 cm) on top."""
    return hills_valleys(difficulty, size_m, horizontal_scale, rng, height_m, max_slope, bumps_m, pad_m, n_dunes)


def smooth_slope(difficulty, size_m=8.0, horizontal_scale=0.05, rng=None, direction=1, max_grade=SLOPE_MAX, pad_m=PAD_M) -> np.ndarray:
    """A square ring that climbs half way to the edge at ``difficulty * max_grade`` and descends back to 0.

    ``direction=-1`` is the mirror image: down first, then back up.
    """
    n = _cells(size_m, horizontal_scale)
    reach = _reach(n, horizontal_scale)
    s, length = _ring_profile(reach, size_m / 2, horizontal_scale, pad_m)
    z = direction * difficulty * max_grade * np.clip(np.minimum(s, length - s), 0.0, None)
    return _zero_border(force_center_pad(z, horizontal_scale, pad_m))


def rough_slope(
    difficulty, size_m=8.0, horizontal_scale=0.05, rng=None, direction=1, max_grade=ROUGH_SLOPE_MAX, bumps_m=SLOPE_BUMPS_M,
    pad_m=PAD_M,
) -> np.ndarray:
    """``smooth_slope`` up to ``ROUGH_SLOPE_MAX`` with 2-4 cm bumps on top."""
    rng = _rng(rng)
    n = _cells(size_m, horizontal_scale)
    z = smooth_slope(difficulty, size_m, horizontal_scale, rng, direction, max_grade, pad_m)
    bumps = bump_layer(n, bumps_m * difficulty, max(1, round(0.1 / horizontal_scale)), rng)
    z += bumps * fade_window(n, horizontal_scale, pad_m=pad_m)
    return _zero_border(force_center_pad(z, horizontal_scale, pad_m))


def steps(
    difficulty,
    size_m=8.0,
    horizontal_scale=0.05,
    rng=None,
    direction=1,
    height_m=STEP_HEIGHT_M,
    depth_m=STEP_DEPTH_M,
    count_max=STEP_COUNT_MAX,
    pad_m=PAD_M,
) -> np.ndarray:
    """1-4 risers of 3-12 cm up a flight, a landing, and the same number back down, in square rings around the pad.

    Risers are one cell wide (vertical). Step depths are 25-45 cm, shortened when needed so both flights fit between the pad and
    the edge. ``direction=-1`` goes down first.
    """
    rng = _rng(rng)
    n = _cells(size_m, horizontal_scale)
    count = 1 + int(math.floor((count_max - 1) * difficulty + 0.5))
    riser = _lerp(*height_m, difficulty)
    reach = _reach(n, horizontal_scale)
    s, length = _ring_profile(reach, size_m / 2, horizontal_scale, pad_m)
    step_depth = min(rng.uniform(*depth_m), (length - STEP_LEAD_M) / (2 * count))
    levels = np.zeros_like(s)
    for k in range(count):  # up flight: riser k starts a step top at height (k + 1) * riser
        levels += riser * (s >= STEP_LEAD_M + k * step_depth)
    top = STEP_LEAD_M + (count - 1) * step_depth + step_depth  # end of the landing
    for k in range(count):  # down flight
        levels -= riser * (s >= top + k * step_depth)
    z = direction * levels
    return _zero_border(force_center_pad(z, horizontal_scale, pad_m))


def _grow(mask: np.ndarray, cells: int) -> np.ndarray:
    """Dilate a boolean mask by ``cells`` in every direction (square neighbourhood)."""
    out = mask
    for _ in range(cells):
        grown = out.copy()
        grown[1:] |= out[:-1]
        grown[:-1] |= out[1:]
        out = grown.copy()
        out[:, 1:] |= grown[:, :-1]
        out[:, :-1] |= grown[:, 1:]
    return out


def _padded(n: int, horizontal_scale: float, pad_m: float = 0.6):
    """Cell centres on the tile plus ``pad_m`` of margin each side, so a shape that would run off the tile is seen to.

    Returns x, y, reach (all ``(m, m)``), ``m`` and the slice that crops back to the tile. Keeping the margin outside every
    allowed region means a clipped gap or kerb is rejected instead of silently losing a piece.
    """
    pad = int(round(pad_m / horizontal_scale))
    m = n + 2 * pad
    x, y = _coords(m, horizontal_scale)
    return x, y, np.maximum(np.abs(x), np.abs(y)), m, np.s_[pad : pad + n, pad : pad + n]


def _touches(mask: np.ndarray, taken: np.ndarray, cells: int) -> bool:
    """True if ``mask`` grown by ``cells`` overlaps ``taken``; only the neighbourhood of ``mask`` is looked at."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return False
    box = (
        slice(max(rows[0] - cells, 0), rows[-1] + cells + 1),
        slice(max(cols[0] - cells, 0), cols[-1] + cells + 1),
    )
    return bool(np.any(_grow(mask[box], cells) & taken[box]))


def _free_centre(rng, half: float, allowed: np.ndarray, taken: np.ndarray, horizontal_scale: float):
    """A random point whose own cell is allowed and still free: the cheap first test before a shape is built around it."""
    m = allowed.shape[0]
    for _ in range(30):
        cx, cy = rng.uniform(-half, half, size=2)
        i, j = int((cx + m * horizontal_scale / 2) / horizontal_scale), int((cy + m * horizontal_scale / 2) / horizontal_scale)
        if allowed[i, j] and not taken[i, j]:
            return cx, cy
    return cx, cy


def _round(x: float) -> int:
    return int(math.floor(x + 0.5))


def _band(x, y, cx, cy, theta, length, width):
    """Mask of a rectangle ``length`` x ``width`` centred on (cx, cy), long axis at ``theta`` rad; also returns (u, v)."""
    u = (x - cx) * math.cos(theta) + (y - cy) * math.sin(theta)
    v = -(x - cx) * math.sin(theta) + (y - cy) * math.cos(theta)
    return (np.abs(u) <= length / 2) & (np.abs(v) <= width / 2), u, v


def blocks_kerbs(
    difficulty,
    size_m=8.0,
    horizontal_scale=0.05,
    rng=None,
    n_blocks=None,
    n_kerbs=None,
    n_clusters=None,
    height_m=BLOCK_HEIGHT_M,
    width_m=BLOCK_WIDTH_M,
    pad_m=PAD_M,
) -> np.ndarray:
    """Low raised obstacles of four kinds, scattered around the pad and kept 10 cm or more apart.

    * blocks: rectangles 0.4-1.2 m wide, half of them with a smaller second tier on top once the height allows;
    * kerbs: ridges 15-30 cm wide and 1.5-4 m long at any angle, to step over;
    * post fields: 4-8 posts 15-25 cm square, each its own height, in a patch about 1.4 m across (foot placement);
    * heights run from 3 cm to ``3 + 9 * difficulty`` cm, tiers included.

    ``n_blocks``, ``n_kerbs`` and ``n_clusters`` override the counts, mostly for tests.
    """
    rng = _rng(rng)
    n = _cells(size_m, horizontal_scale)
    x, y, reach, m, crop = _padded(n, horizontal_scale)
    half = size_m / 2
    high = _lerp(*height_m, difficulty)
    low = height_m[0]
    n_blocks = 12 + _round(10 * difficulty) if n_blocks is None else n_blocks
    n_kerbs = 7 + _round(8 * difficulty) if n_kerbs is None else n_kerbs
    n_clusters = 3 + _round(5 * difficulty) if n_clusters is None else n_clusters
    allowed = (reach >= pad_m / 2 + 0.2) & (reach <= half - 0.25)
    z = np.zeros((m, m))
    taken = np.zeros((m, m), dtype=bool)
    apart = 2  # cells of bare ground between features

    def centre():
        return _free_centre(rng, half, allowed, taken, horizontal_scale)

    def settle(mask):
        if not mask.any() or not np.all(allowed[mask]) or _touches(mask, taken, apart):
            return False
        taken[mask] = True
        return True

    def height():
        return rng.uniform(low, high)

    def block():
        w, h = rng.uniform(*width_m, size=2)
        cx, cy = centre()
        mask, _, _ = _band(x, y, cx, cy, 0.0, w, h)
        if not settle(mask):
            return
        if high >= 2 * low and rng.random() < 0.5:  # a second tier
            base = rng.uniform(low, high - low)
            top = rng.uniform(low, high - base)
            z[mask] = base
            inner, _, _ = _band(x, y, cx + rng.uniform(-w / 6, w / 6), cy + rng.uniform(-h / 6, h / 6), 0.0, w * 0.5, h * 0.5)
            z[inner & mask] = base + top
        else:
            z[mask] = height()

    def kerb():
        length, width = rng.uniform(1.5, 4.0), rng.uniform(0.15, 0.30)
        cx, cy = centre()
        mask, _, _ = _band(x, y, cx, cy, rng.uniform(0, math.pi), length, width)
        if settle(mask):
            z[mask] = height()

    def posts():
        cx, cy = centre()
        wanted = int(rng.integers(4, 9))
        reach_m = 0.95  # patch radius plus half a post
        i0 = max(int((cx - reach_m + m * horizontal_scale / 2) / horizontal_scale), 0)
        j0 = max(int((cy - reach_m + m * horizontal_scale / 2) / horizontal_scale), 0)
        i1 = min(i0 + int(2 * reach_m / horizontal_scale) + 1, m)
        j1 = min(j0 + int(2 * reach_m / horizontal_scale) + 1, m)
        box = (slice(i0, i1), slice(j0, j1))
        lx, ly = x[box], y[box]
        local = np.zeros(lx.shape, dtype=bool)
        heights = np.zeros(lx.shape)
        count = 0
        for _ in range(wanted * 8):
            px, py = cx + rng.uniform(-0.7, 0.7), cy + rng.uniform(-0.7, 0.7)
            side = rng.uniform(0.15, 0.25)
            post = (np.abs(lx - px) <= side / 2) & (np.abs(ly - py) <= side / 2)
            if post.any() and not _touches(post, local, 2):
                local |= post
                heights[post] = height()
                count += 1
                if count == wanted:
                    break
        mask = np.zeros((m, m), dtype=bool)
        mask[box] = local
        if settle(mask):
            z[box][local] = heights[local]

    for kind, count, tries in ((block, n_blocks, 40), (kerb, n_kerbs, 40), (posts, n_clusters, 120)):
        for _ in range(count):
            for _ in range(tries):
                before = taken.sum()
                kind()
                if taken.sum() != before:
                    break
    z = z[crop]
    return _zero_border(force_center_pad(z, horizontal_scale, pad_m))


def gaps(
    difficulty,
    size_m=8.0,
    horizontal_scale=0.05,
    rng=None,
    n_trenches=None,
    n_pits=None,
    n_bridged=None,
    n_double=None,
    n_stone_fields=None,
    angle=None,
    width_m=GAP_WIDTH_M,
    depth_m=GAP_DEPTH_M,
    pad_m=PAD_M,
    clearance_m=GAP_CLEARANCE_M,
) -> np.ndarray:
    """Holes in the ground with vertical walls, five kinds, to step over, around, across or between.

    * trenches: 0.8-3 m long, 5 cm wide at difficulty 0 up to 25 cm at 1;
    * pits: 15-40 cm across;
    * bridged trenches (from difficulty 0.25): a trench cut by a solid bridge 60 cm wide;
    * double trenches (from 0.4): two parallel trenches 60-90 cm apart, so two steps in a row;
    * stone fields (from 0.5): a moat 55-80 cm wide with 3-5 stepping stones 25-35 cm across inside it.

    Depth is 10 cm at difficulty 0 up to 30 cm at 1 for the deepest gap; the others are somewhere between 10 cm and that. Gaps
    stay ``clearance_m`` (default ``GAP_CLEARANCE_M``; lower it, with the counts, for a denser field) away from the pad, the border and each other (a stone field is one gap, its stones are ground).
    The counts and ``angle`` (rad, for every straight gap) override the random draw, mostly for tests.
    """
    rng = _rng(rng)
    n = _cells(size_m, horizontal_scale)
    x, y, reach, m, crop = _padded(n, horizontal_scale)
    half = size_m / 2
    clear = max(1, round(clearance_m / horizontal_scale))
    deepest = _lerp(*depth_m, difficulty)
    max_width = _lerp(*width_m, difficulty)
    n_trenches = 8 + _round(6 * difficulty) if n_trenches is None else n_trenches
    n_pits = 8 + _round(10 * difficulty) if n_pits is None else n_pits
    n_bridged = (int(difficulty >= 0.25) + int(difficulty >= 0.5) + int(difficulty >= 0.75)) if n_bridged is None else n_bridged
    n_double = (int(difficulty >= 0.4) + int(difficulty >= 0.8)) if n_double is None else n_double
    n_stone_fields = (int(difficulty >= 0.5) + int(difficulty >= 0.9)) if n_stone_fields is None else n_stone_fields
    allowed = (reach >= pad_m / 2 + clearance_m) & (reach <= half - clearance_m)
    z = np.zeros((m, m))
    taken = np.zeros((m, m), dtype=bool)

    def centre():
        return _free_centre(rng, half, allowed, taken, horizontal_scale)

    def trench_width():
        return max(width_m[0], rng.uniform(0.7, 1.0) * max_width)

    def direction():
        return rng.uniform(0, math.pi) if angle is None else angle

    def trench():
        mask, _, _ = _band(x, y, *centre(), direction(), rng.uniform(*TRENCH_LENGTH_M), trench_width())
        return mask

    def pit():
        cx, cy = centre()
        return (x - cx) ** 2 + (y - cy) ** 2 <= (rng.uniform(*PIT_SIZE_M) / 2) ** 2

    def bridged():
        length = rng.uniform(1.6, 3.0)
        mask, u, _ = _band(x, y, *centre(), direction(), length, trench_width())
        bridge = rng.uniform(-length / 2 + 0.7, length / 2 - 0.7)
        return mask & (np.abs(u - bridge) > 0.30)

    def double():
        length, width, sep = rng.uniform(1.0, 2.5), trench_width(), rng.uniform(0.60, 0.90)
        cx, cy = centre()
        theta = direction()
        _, _, v = _band(x, y, cx, cy, theta, length, width)
        offset = (sep + width) / 2
        mask, _, _ = _band(x, y, cx, cy, theta, length, 2 * offset + width)
        return mask & (np.abs(np.abs(v) - offset) <= width / 2)

    def stone_field():
        stones, spacing = int(rng.integers(3, 6)), rng.uniform(0.5, 0.65)
        length, moat, size = stones * spacing, rng.uniform(0.55, 0.80), rng.uniform(0.25, 0.35)
        mask, u, v = _band(x, y, *centre(), direction(), length, moat)
        slack = max(0.0, (moat - size) / 2 - 0.1)
        for k in range(stones):
            uk, vk = -length / 2 + (k + 0.5) * spacing, rng.uniform(-slack, slack)
            mask &= ~((np.abs(u - uk) <= size / 2) & (np.abs(v - vk) <= size / 2))
        return mask

    placed = 0
    kinds = (
        [stone_field] * n_stone_fields
        + [double] * n_double
        + [bridged] * n_bridged
        + [trench] * n_trenches
        + [pit] * n_pits
    )
    for make_mask in kinds:
        for _ in range(60):
            mask = make_mask()
            if not mask.any() or not np.all(allowed[mask]) or _touches(mask, taken, clear):
                continue
            taken |= mask
            z[mask] = -(deepest if placed == 0 else rng.uniform(depth_m[0], deepest))
            placed += 1
            break
    return z[crop]


TERRAINS = {
    "flat": flat,
    "rough_two_scale": rough_two_scale,
    "hills_valleys": hills_valleys,
    "rough_hills_valleys": rough_hills_valleys,
    "smooth_slope": smooth_slope,
    "rough_slope": rough_slope,
    "steps": steps,
    "blocks_kerbs": blocks_kerbs,
    "gaps": gaps,
}
