# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Speed and GPU memory of the depth camera, with and without the D435 sensor model.

One configuration per process (Kit starts once), or the whole grid as a table:

    isaaclab.sh -p src/env/tools/bench_depth.py --backend raycast --num_envs 1024 --noise on
    isaaclab.sh -p src/env/tools/bench_depth.py --table --num_envs_list 256 512 1024 2048 [--backends raycast]

Every configuration starts Kit (a minute or more), so the full grid takes a while.

``--noise off`` steps the env with the camera only; ``--noise on`` also builds ``mdp.DepthImage`` (add_noise=True) and calls
it every step, which is what training does. Memory is the drop in free GPU memory from before the env existed to after the
timed steps, so anything else running on the GPU shows up in it: run it on an idle GPU for numbers worth quoting.
"""

import argparse
import json
import subprocess
import sys

parser = argparse.ArgumentParser(description="Depth camera speed / VRAM benchmark.")
parser.add_argument("--backend", choices=["raycast", "rtx"], default="raycast")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--noise", choices=["on", "off"], default="on")
parser.add_argument("--steps", type=int, default=100, help="Timed env steps (after a warm-up of 10).")
parser.add_argument("--task", type=str, default="Quadruped-Locomotion-Go2-Rough-Vision")
parser.add_argument("--table", action="store_true", help="Run the whole grid, one process each, and print a markdown table.")
parser.add_argument("--num_envs_list", type=int, nargs="+", default=[256, 512, 1024, 2048])
parser.add_argument("--backends", nargs="+", choices=["raycast", "rtx"], default=["raycast", "rtx"], help="For --table.")
parser.add_argument("--timeout", type=int, default=900, help="Seconds allowed per configuration in --table mode.")


def run_table(args) -> None:
    rows = []
    for backend in args.backends:
        for n in args.num_envs_list:
            for noise in ("off", "on"):
                cmd = [sys.executable, __file__, "--backend", backend, "--num_envs", str(n), "--noise", noise,
                       "--steps", str(args.steps), "--task", args.task, "--headless", "--enable_cameras"]
                try:
                    out = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout).stdout
                    line = next((ln for ln in out.splitlines() if ln.startswith("BENCH ")), None)
                    result = json.loads(line[6:]) if line else {"error": "no result (crashed or out of memory)"}
                except subprocess.TimeoutExpired:
                    result = {"error": "timed out"}
                rows.append((backend, n, noise, result))
                print(f"{backend} {n} noise={noise}: {result}", flush=True)
    print("\n| backend | envs | noise term | steps/s | ms/step | GPU memory (MiB) |\n|---|---|---|---|---|---|")
    for backend, n, noise, r in rows:
        if "error" in r:
            print(f"| {backend} | {n} | {noise} | {r['error']} | | |")
        else:
            print(f"| {backend} | {n} | {noise} | {r['steps_per_s']:.1f} | {r['ms_per_step']:.1f} | {r['gpu_mib']:.0f} |")


if "--table" in sys.argv:
    run_table(parser.parse_known_args()[0])
    sys.exit(0)

from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = args_cli.backend == "rtx"
app = AppLauncher(args_cli).app

import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.managers import ObservationTermCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import quadruped_go2_locomotion  # noqa: E402, F401
from quadruped_go2_locomotion.mdp import DepthImage  # noqa: E402


def used_mib() -> float:
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def main() -> dict:
    before = used_mib()
    cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    cfg.depth.backend = args_cli.backend
    cfg.depth.add_noise = args_cli.noise == "on"
    env = gym.make(args_cli.task, cfg=cfg)
    env.reset()
    u = env.unwrapped
    term = DepthImage(ObservationTermCfg(func=DepthImage, params={}), u) if args_cli.noise == "on" else None
    zero = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)

    def one_step():
        env.step(zero)
        if term is not None:
            term(u)

    for _ in range(10):
        one_step()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args_cli.steps):
        one_step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    result = {
        "backend": args_cli.backend,
        "num_envs": args_cli.num_envs,
        "noise": args_cli.noise,
        "steps_per_s": args_cli.steps / elapsed,
        "ms_per_step": 1000.0 * elapsed / args_cli.steps,
        "gpu_mib": used_mib() - before,
    }
    env.close()
    return result


if __name__ == "__main__":
    result = main()
    print("BENCH " + json.dumps(result), flush=True)
    sys.stdout.flush()
    import os

    os._exit(0)
