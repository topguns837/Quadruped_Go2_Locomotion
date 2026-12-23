# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Score a policy on every terrain type and difficulty row: a fixed, repeatable course in Isaac Sim.

Every terrain column x every chosen difficulty row x `--reps` robots is placed at its tile centre (the flat pad), facing
+x, and follows the same scripted command: forward, then a turn, then stand. Every control step is credited to the tile
the robot is on *at that step* (see terrain_scoring.py), so a walk over several tiles scores each of them. Writes one CSV
line per (terrain type, row) and prints a table of the success rates.

    ../IsaacLab/isaaclab.sh -p src/play/eval_terrain.py --headless --checkpoint models/11_24_26_obs_stacking_with_height

* `--condition clean` (default): the Rough play task, nominal physics, no observation noise, no pushes, no action delay.
* `--condition realistic`: the Rough training task with pushes, force kicks and action latency at full strength
  (difficulty scale 1). Start-up parameter randomisation (friction, mass, gains) is not applied.

Any model the play script takes works (checkpoint rules: src/common/model_paths.py). The input layer, gains and action
scale come from the model's own params/env.yaml (policy_interface.py), so the 47- and 288-input models both load.
The tracking error is measured from the first step of each command segment (no settle window); it is the same for every
policy, so comparisons between policies are fair.
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_SRC, "common"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cli_args  # isort: skip
import model_paths  # isort: skip
import policy_interface  # isort: skip
import terrain_play  # isort: skip
import terrain_scoring as scoring  # isort: skip

parser = argparse.ArgumentParser(description="Score a policy per terrain type and difficulty row.")
parser.add_argument("--task", type=str, default=None, help="Rough task to build (default follows --condition).")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point", help="RL agent configuration entry point.")
parser.add_argument("--seed", type=int, default=0, help="Seed of the environment (the course itself is fixed).")
parser.add_argument("--reps", type=int, default=2, help="Robots per terrain column and row.")
parser.add_argument(
    "--rows", type=str, default="0,2,5,7,9", help="Difficulty rows to score, comma separated (0 easiest)."
)
parser.add_argument(
    "--zero_depth", action="store_true", default=False,
    help="Diagnostic: blank the depth observation group before the policy sees it. Compare with a normal run to see whether the "
    "policy uses the camera at all. See also --shuffle_depth, the control for it.",
)
parser.add_argument(
    "--shuffle_depth", action="store_true", default=False,
    help="Diagnostic: give every robot another robot's depth image/features (keeps the values in the normal range, breaks the "
    "link to the robot's own terrain). A policy that uses depth gets worse; one that ignores it does not.",
)
parser.add_argument(
    "--ablate_group", type=str, default=None,
    help="With --zero_depth / --shuffle_depth: which observation group to replace (default: the policy's depth group). "
    "Use `--ablate_group terrain` on a privileged teacher to test whether it uses the heightmap (zero = 'the ground is where a "
    "normal stance expects it').",
)
parser.add_argument("--condition", choices=("clean", "realistic"), default="clean")
parser.add_argument("--out", type=str, default=None, help="CSV to write (default: <run>/eval_terrain/<condition>.csv).")
parser.add_argument("--max_cols", type=int, default=None, help="Score only the first N terrain columns (smoke tests).")
parser.add_argument(
    "--deploy_profile", type=str, default=None, help="A src/deploy/profiles/ name: score the model it points at."
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.task is None:
    args_cli.task = (
        "Quadruped-Locomotion-Go2-Rough-Play" if args_cli.condition == "clean" else "Quadruped-Locomotion-Go2-Rough"
    )
sys.argv = [sys.argv[0]] + cli_args.with_hydra_log_dir(hydra_args)

simulation_app = AppLauncher(args_cli).app

"""Rest everything follows."""

import gymnasium as gym
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.managers import SceneEntityCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import quadruped_go2_locomotion  # noqa: F401
from quadruped_go2_locomotion.mdp import terrain_reference as tref
from quadruped_go2_locomotion.mdp import terrain_relative as tr
from quadruped_go2_locomotion.mdp import terrain_rewards as trw
from quadruped_go2_locomotion.terrains import terrain_config as tcfg

FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
SCRIPT = [  # (seconds, [lin_x, lin_y, ang_z, pitch, lean])
    (6.0, [0.6, 0.0, 0.0, 0.0, 0.0]),  # 3.6 m: stays inside the 8 m tile (4 m from its centre)
    (4.0, [0.0, 0.0, 0.8, 0.0, 0.0]),
    (4.0, [0.0, 0.0, 0.0, 0.0, 0.0]),
]
FOOT_RADIUS_M = 0.022
CONTACT_N = 1.0


def run_course(env, policy, dt: float) -> scoring.StepRecords:
    u = env.unwrapped
    n = u.num_envs
    robot = u.scene["robot"]
    ref = tref.get(u)
    cmd_term = u.command_manager.get_term("base_velocity")
    cmd_term.enable_manual_override()
    feet_asset = SceneEntityCfg("robot", body_names=FEET)
    feet_asset.resolve(u.scene)
    feet_sensor = SceneEntityCfg("contact_forces", body_names=FEET)
    feet_sensor.resolve(u.scene)
    sensor = u.scene.sensors["contact_forces"]

    steps = [(round(sec / dt), cmd) for sec, cmd in SCRIPT]
    total = sum(k for k, _ in steps)
    out = {k: np.zeros((total, n), dtype=np.float32) for k in (
        "commanded_m", "covered_m", "sq_err", "stumble", "edge", "clearance", "torque")}
    tile = np.zeros((2, total, n), dtype=np.int64)
    alive_now = torch.ones(n, dtype=torch.bool, device=u.device)
    alive = np.zeros((total, n), dtype=bool)
    fell = np.zeros((total, n), dtype=bool)

    obs = env.get_observations()
    t = 0
    for count, cmd in steps:
        cmd_term.set_manual_command(list(cmd))
        for _ in range(count):
            # state the robot is in while this step's command acts
            pos = robot.data.root_pos_w[:, :2]
            r, c = ref.tile_index(pos)
            vel = robot.data.root_lin_vel_b[:, :2]
            wz = robot.data.root_ang_vel_b[:, 2]
            c_xy = torch.tensor(cmd[:2], device=u.device).expand(n, 2)
            speed = torch.linalg.norm(c_xy, dim=-1)
            direction = c_xy / speed.clamp(min=1e-6)[:, None]
            along = (vel * direction).sum(-1) * dt
            out["commanded_m"][t] = (speed * dt).cpu().numpy()
            out["covered_m"][t] = torch.where(speed > 1e-6, along, torch.zeros_like(along)).cpu().numpy()
            out["sq_err"][t] = (((vel - c_xy) ** 2).sum(-1) + (wz - cmd[2]) ** 2).cpu().numpy()
            hist = sensor.data.net_forces_w_history[:, :, feet_sensor.body_ids, :]
            out["stumble"][t] = tr.stumble(hist).cpu().numpy()
            out["edge"][t] = trw.foot_edge(u, feet_sensor, feet_asset, min_level=0).cpu().numpy()
            force = torch.linalg.norm(sensor.data.net_forces_w[:, feet_sensor.body_ids, :], dim=-1)
            swing = force <= CONTACT_N
            height = trw.foot_height_above_ground(u, robot, feet_asset.body_ids) - FOOT_RADIUS_M
            mean_swing = (height * swing).sum(-1) / swing.sum(-1).clamp(min=1)
            out["clearance"][t] = torch.where(swing.any(-1), mean_swing, torch.full_like(mean_swing, float("nan"))).cpu().numpy()
            out["torque"][t] = robot.data.applied_torque.abs().mean(-1).cpu().numpy()
            tile[0, t], tile[1, t] = r.cpu().numpy(), c.cpu().numpy()
            alive[t] = alive_now.cpu().numpy()

            with torch.inference_mode():
                actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            fall = u.termination_manager.terminated & alive_now
            fell[t] = fall.cpu().numpy()
            alive_now = alive_now & ~dones.bool()  # a reset robot starts a new episode we do not score
            t += 1
    return scoring.StepRecords(row=tile[0], col=tile[1], alive=alive, fell=fell, **out)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    mix = tcfg.load(tcfg.DEFAULT_PATH) if getattr(env_cfg, "terrain_config", None) in (None, tcfg.DEFAULT_PATH) else tcfg.load(env_cfg.terrain_config)
    labels = terrain_play.column_labels(mix)
    cols = list(range(len(labels) if args_cli.max_cols is None else min(args_cli.max_cols, len(labels))))
    rows = sorted({int(x) for x in args_cli.rows.split(",")})
    if rows[-1] >= mix.rows:
        raise SystemExit(f"--rows asks for row {rows[-1]} but the terrain has {mix.rows} rows (0..{mix.rows - 1})")
    env_cfg.scene.num_envs = len(cols) * len(rows) * args_cli.reps
    env_cfg.seed = agent_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    # fixed start: tile centre, facing +x, default joints (the pad is flat there)
    env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    env_cfg.events.reset_base.params["velocity_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
    env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    env_cfg.curriculum.terrain_levels = None  # robots stay where the course puts them
    if args_cli.condition == "realistic":
        env_cfg.curriculum.difficulty = None  # pinned to 1 below
    # a robot that falls is not rescored: stop the env timing it out underneath the script
    env_cfg.episode_length_s = 120.0

    resume_path = model_paths.resolve_from_cli(args_cli, agent_cfg, hydra_args)
    env_cfg.log_dir = model_paths.output_dir(resume_path)
    profile = model_paths.deploy_profile_path(args_cli.deploy_profile) if args_cli.deploy_profile else None
    policy_interface.configure(os.path.abspath(resume_path), env_cfg, agent_cfg, hydra_args, deploy_profile=profile)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    u = env.unwrapped
    if args_cli.condition == "realistic":
        u.difficulty_scale = 1.0
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    dims, groups = env.unwrapped.observation_manager.group_obs_dim, agent_cfg.to_dict()["obs_groups"]
    mismatch = policy_interface.dimension_error(resume_path, dims, groups)
    if mismatch:
        policy_interface.exit_with_error(mismatch)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    if policy_interface.critic_differs(resume_path, dims, groups):
        policy_interface.load_actor_only(runner, resume_path)
    else:
        runner.load(resume_path)
    policy = runner.get_inference_policy(device=u.device)
    if args_cli.zero_depth or args_cli.shuffle_depth:
        policy = policy_interface.ablate_depth(
            policy, args_cli.ablate_group or agent_cfg.to_dict()["policy"].get("depth_group", "depth"),
            "zero" if args_cli.zero_depth else "shuffle",
        )
        print(f"[INFO] ablation of group {args_cli.ablate_group or 'depth'}: the policy sees {'zeros' if args_cli.zero_depth else 'another robot'}'s values")

    terrain_play.place_robots(u, cols, rows, args_cli.reps)
    env.reset()
    dt = u.step_dt
    print(f"[INFO] {env_cfg.scene.num_envs} robots: {len(cols)} columns x rows {rows} x {args_cli.reps} reps, {args_cli.condition}")
    rec = run_course(env, policy, dt)
    # column index -> terrain type for the scorer
    cells = {k: v for k, v in scoring.score(rec, labels, dt).items() if k[1] in rows}  # only the rows asked for
    types = sorted({labels[c] for c in cols})
    print(f"[RESULT] model {resume_path}, condition {args_cli.condition}, seed {args_cli.seed}")
    print("[RESULT] success rate = visits that did not fall and covered >= 80% of the commanded distance")
    print(scoring.format_table(cells, types, rows))
    for name, s in scoring.summary_by_type(cells, types).items():
        print(f"[RESULT] {name}: success {100 * s['success_rate']:.0f}%  falls {100 * s['fall_rate']:.0f}%  visits {s['visits']}")
    out = args_cli.out or os.path.join(os.path.dirname(os.path.abspath(resume_path)), "eval_terrain", f"{args_cli.condition}.csv")
    if "models" + os.sep in os.path.abspath(out) and args_cli.out is None:
        out = os.path.join(env_cfg.log_dir, "eval_terrain", f"{args_cli.condition}.csv")  # never write into models/
    scoring.write_csv(out, cells)
    print(f"[RESULT] wrote {out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
