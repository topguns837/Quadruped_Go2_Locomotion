# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
@brief Measure foot dragging from a per-step trace (.npz): foot height by forward kinematics, swing apex, air time, duty.

@details The traces written by ``play.py --trace_out`` / ``sim2sim_mujoco.py --trace_out`` carry foot contact force but
not foot height. This rebuilds the foot positions with the MuJoCo Go2 model (``go2_model.build_model``) from each step's
``root_pos`` / ``root_quat`` / ``joint_pos`` (kinematics only, no physics), so the SAME analysis runs on an Isaac trace,
a MuJoCo trace or a hardware trace that carries those fields.

It reports, over the steps where a lin/yaw velocity is commanded (the steps the gait terms act on):
- swing apex clearance: peak foot-sphere centre height minus the foot radius (0.022 m), per swing, with its median and
  the share of swings that never clear 2 cm / 4 cm  -> the direct dragging metric;
- duty (fraction of time a foot is down), median swing time, share of swings shorter than 80 ms;
- the mean VALUE (before weight) of the training reward terms ``foot_swing_clearance`` and ``foot_lift`` as the env
  computes them, and the weight that makes the clearance penalty cost a chosen budget (per second), for calibration.

Foot speed is the contact-point speed, computed exactly as the env does (centre velocity corrected for rolling with the
foot's angular velocity from the kinematics); ``stance_speed_floor`` is the median speed of planted feet, ~0 when nothing
scuffs.

Usage (needs mujoco + numpy; Isaac Sim's python has both):
    python.sh src/sim2sim/foot_clearance.py a.npz [b.npz ...] [--budget 1.0] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

FOOT_RADIUS = 0.022
FOOT_GEOMS = ("FL", "FR", "RL", "RR")  # same order as the traces' foot_force: FL, FR, RL, RR
CONTACT_N = 1.0  # a foot is "down" above this normal force (matches the trace-based duty used elsewhere)
CMD_EPS = 1e-2  # a velocity is commanded when |lin_x|, |lin_y| or |ang_z| exceeds this (rewards._CMD_EPS)
SKIP_STEPS = 50  # drop the initial settling steps

# the training reward settings the numbers are computed with
CLEARANCE = {"target_height": 0.07, "rest_height": FOOT_RADIUS, "speed_scale": 0.1}
LIFT_OLD = {"min_height": 0.03, "std": 0.1}  # iter4_realistic
LIFT_NEW = {"min_height": 0.07, "std": 0.03}  # iter5_gait_yaw


def foot_kinematics(trace: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    @brief Foot-sphere centre positions, orientations and radii in the world frame, by forward kinematics.

    @details Uses the MuJoCo Go2 model from go2_model.build_model; no physics is stepped.

    @param trace Trace fields with root_pos, root_quat (wxyz), joint_pos and joint_names.
    @return (positions (T, 4, 3), orientations (T, 4, 3, 3), sphere radii (4,)), feet in FOOT_GEOMS order.
    """
    import sys

    import mujoco

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from go2_model import build_model

    model, _ = build_model()
    data = mujoco.MjData(model)
    names = [str(n) for n in trace["joint_names"]]
    qadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in names])
    geoms = [model.geom(n).id for n in FOOT_GEOMS]
    T = len(trace["joint_pos"])
    pos = np.zeros((T, 4, 3))
    rot = np.zeros((T, 4, 3, 3))
    for t in range(T):
        data.qpos[0:3] = trace["root_pos"][t]
        data.qpos[3:7] = trace["root_quat"][t]
        data.qpos[qadr] = trace["joint_pos"][t]
        mujoco.mj_kinematics(model, data)
        pos[t] = data.geom_xpos[geoms]
        rot[t] = data.geom_xmat[geoms].reshape(4, 3, 3)
    return pos, rot, np.array([model.geom_size[g][0] for g in geoms])


def angular_velocity_world(rot: np.ndarray, dt: float) -> np.ndarray:
    """
    @brief World-frame angular velocity of each foot from a rotation-matrix sequence, by central differences.

    @param rot Foot orientations, shape (T, 4, 3, 3).
    @param dt Step period in seconds.
    @return Angular velocity, shape (T, 4, 3); one-sided at the first and last step.
    """
    nxt = np.concatenate([rot[1:], rot[-1:]], axis=0)
    prv = np.concatenate([rot[:1], rot[:-1]], axis=0)
    span = np.full(len(rot), 2.0 * dt)
    span[0] = span[-1] = dt
    d = nxt @ np.swapaxes(prv, -1, -2)  # rotation accumulated over the span
    skew = 0.5 * (d - np.swapaxes(d, -1, -2))
    vee = np.stack([skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]], axis=-1)
    return vee / span[:, None, None]


def contact_point_speed(pos: np.ndarray, rot: np.ndarray, dt: float, radius: float = FOOT_RADIUS) -> np.ndarray:
    """
    @brief Horizontal speed of the point of each foot sphere that touches the ground.

    @details Same formula as ``foot_sliding_exp`` / ``foot_swing_clearance`` in the env: the sphere CENTRE moves at w x r
    while a leg rotates over a planted foot (a rolling term, ~0.06 m/s at 3 rad/s), so the contact point at ``-r z`` below
    the centre is ``v_centre + w x (-r z) = v_centre + (-r w_y, +r w_x)``.

    @param pos Foot-sphere centre positions, shape (T, 4, 3).
    @param rot Foot orientations, shape (T, 4, 3, 3).
    @param dt Step period in seconds.
    @param radius Foot-sphere radius (m).
    @return Speeds in m/s, shape (T, 4).
    """
    v = np.gradient(pos, dt, axis=0)
    w = angular_velocity_world(rot, dt)
    vx = v[..., 0] - radius * w[..., 1]
    vy = v[..., 1] + radius * w[..., 0]
    return np.hypot(vx, vy)


def velocity_commanded(command: np.ndarray) -> np.ndarray:
    """
    @brief Per step: whether any of lin_x, lin_y or ang_z is commanded beyond CMD_EPS.

    @param command Command per step, shape (T, >=3).
    @return Boolean array of shape (T,).
    """
    return (np.abs(command[:, :3]) > CMD_EPS).any(axis=1)


def swing_clearance_value(z, speed, target_height, rest_height, speed_scale) -> np.ndarray:
    """
    @brief numpy twin of mdp/gait_math.swing_clearance_penalty (mean over feet, per step).

    @param z Foot-sphere centre heights, shape (T, 4).
    @param speed Contact-point speeds, shape (T, 4).
    @param target_height Height at or above which a foot costs nothing (m).
    @param rest_height Foot-sphere centre height on the ground (m).
    @param speed_scale Speed scale of the tanh (m/s).
    @return Penalty per step, shape (T,).
    """
    shortfall = np.clip((target_height - z) / (target_height - rest_height), 0.0, 1.0)
    return (shortfall * np.tanh(speed / speed_scale)).mean(axis=1)


def foot_lift_value(z, down, min_height, std) -> np.ndarray:
    """
    @brief numpy twin of mdp/rewards.foot_lift_exp before the command gate (mean over feet, per step).

    @param z Foot-sphere centre heights, shape (T, 4).
    @param down Boolean contact flags, shape (T, 4); feet in contact score 1.
    @param min_height Height at or above which a swing foot scores 1 (m).
    @param std Decay length of the kernel (m).
    @return Score per step, shape (T,).
    """
    k = np.exp(np.clip(z - min_height, None, 0.0) / std)
    return np.where(down, 1.0, k).mean(axis=1)


def air_runs(down: np.ndarray, valid: np.ndarray):
    """
    @brief Each run of airborne steps for a foot that lies entirely inside the valid window.

    @details Runs cut by the window ends are skipped because their length is unknown.

    @param down Boolean contact flags, shape (T, F).
    @param valid Boolean mask of the steps to count, shape (T,).
    @return Generator of (foot, start, end_exclusive).
    """
    T, F = down.shape
    for f in range(F):
        t = 0
        while t < T:
            if not down[t, f]:
                s = t
                while t < T and not down[t, f]:
                    t += 1
                if valid[s:t].all() and s > 0 and t < T:  # skip runs cut by the window ends (unknown length)
                    yield f, s, t
            else:
                t += 1


def analyse(trace: dict, pos: np.ndarray, rot: np.ndarray, *, budget: float = 1.0) -> dict:
    """
    @brief Foot-dragging metrics of one trace: swing apex, duty, swing time and the reward-term values.

    @param trace Trace fields from load_trace.
    @param pos Foot positions from foot_kinematics, shape (T, 4, 3).
    @param rot Foot orientations from foot_kinematics, shape (T, 4, 3, 3).
    @param budget Target cost of the clearance penalty, reward units per second, used for weight_for_budget.
    @return Metrics by name; NaN where there is no sample.
    """
    dt = float(trace["dt"])
    z = pos[:, :, 2]
    speed = contact_point_speed(pos, rot, dt)
    force = np.asarray(trace["foot_force"])
    down = force > CONTACT_N
    fell = np.asarray(trace["fell"]).astype(bool)
    keep = ~fell
    keep[:SKIP_STEPS] = False
    moving = velocity_commanded(np.asarray(trace["command"])) & keep

    apex, dur = [], []
    for f, s, e in air_runs(down, moving):
        apex.append(z[s:e, f].max() - FOOT_RADIUS)
        dur.append((e - s) * dt)
    apex, dur = np.array(apex), np.array(dur)

    clr = swing_clearance_value(z, speed, **CLEARANCE)
    lift_old = foot_lift_value(z, down, **LIFT_OLD)
    lift_new = foot_lift_value(z, down, **LIFT_NEW)
    stance_speed = speed[down & keep[:, None]]
    planted_z = z[down & keep[:, None]]

    def mean(x, mask):
        """
        @brief Mean of x over the masked steps.

        @param x Per-step values.
        @param mask Boolean mask of the steps to include.
        @return The mean, or NaN when the mask is empty.
        """
        return float(x[mask].mean()) if mask.any() else float("nan")

    clr_all = mean(clr * moving, keep)  # mean over ALL kept steps with the gate applied: what Episode_Reward averages
    out = {
        "steps": int(keep.sum()),
        "moving_fraction": float(moving.sum() / max(keep.sum(), 1)),
        "swings": int(len(apex)),
        "swing_apex_clearance_cm_median": float(np.median(apex) * 100) if len(apex) else float("nan"),
        "swing_apex_clearance_cm_p10": float(np.percentile(apex, 10) * 100) if len(apex) else float("nan"),
        "swing_apex_clearance_cm_p90": float(np.percentile(apex, 90) * 100) if len(apex) else float("nan"),
        "swings_below_2cm": float((apex < 0.02).mean()) if len(apex) else float("nan"),
        "swings_below_4cm": float((apex < 0.04).mean()) if len(apex) else float("nan"),
        "moving_duty": float(down[moving].mean()) if moving.any() else float("nan"),
        "swing_time_ms_median": float(np.median(dur) * 1000) if len(dur) else float("nan"),
        "swings_shorter_than_80ms": float((dur < 0.08).mean()) if len(dur) else float("nan"),
        "planted_foot_z_median_cm": float(np.median(planted_z) * 100) if planted_z.size else float("nan"),
        "stance_speed_floor_m_s": float(np.median(stance_speed)) if stance_speed.size else float("nan"),
        # reward-term VALUES (before weight), averaged over all kept steps like Episode_Reward
        "value_foot_swing_clearance": clr_all,
        # numpy twin of foot_sliding_exp (planted feet only, std 0.2): iter4 logged ~0.19 in training (weight -1.0)
        "value_foot_sliding": mean(np.where(down, 1.0 - np.exp(-speed / 0.2), 0.0).mean(axis=1), keep),
        "value_foot_lift_iter4_ungated": mean(lift_old, keep),
        "value_foot_lift_new_gated": mean(lift_new * moving, keep),
        "value_foot_lift_new_ungated": mean(lift_new, keep),
        "weight_for_budget": float(-budget / clr_all) if clr_all and clr_all > 0 else float("nan"),
        "budget_per_s": budget,
    }
    return out


def load_trace(path: str) -> dict:
    """
    @brief Load a trace .npz and check it has the fields the analysis needs.

    @param path Trace file.
    @return {field: array}.
    @throws ValueError The trace lacks dt, joint_names, joint_pos, root_pos, root_quat, foot_force, command or fell.
    """
    z = np.load(path, allow_pickle=True)
    missing = [k for k in ("dt", "joint_names", "joint_pos", "root_pos", "root_quat", "foot_force", "command", "fell")
               if k not in z.files]
    if missing:
        raise ValueError(f"{path}: trace lacks {missing}")
    return {k: z[k] for k in z.files}


def main() -> int:
    """
    @brief CLI entry point: print the foot-clearance metrics of each trace and optionally write them as JSON.

    @return 0.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traces", nargs="+", help=".npz traces from play.py / sim2sim_mujoco.py --trace_out")
    ap.add_argument("--budget", type=float, default=1.0, help="target cost of the clearance penalty, reward units per second")
    ap.add_argument("--json", default=None, help="also write the metrics here")
    args = ap.parse_args()

    results = {}
    for path in args.traces:
        trace = load_trace(path)
        pos, rot, radii = foot_kinematics(trace)
        if not np.allclose(radii, FOOT_RADIUS, atol=1e-3):
            print(f"[WARN] foot geom radii {radii} differ from {FOOT_RADIUS}")
        results[path] = analyse(trace, pos, rot, budget=args.budget)
        print(f"\n{path}")
        for k, v in results[path].items():
            print(f"  {k:36s} {v:10.4f}" if isinstance(v, float) else f"  {k:36s} {v:10d}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2, allow_nan=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
