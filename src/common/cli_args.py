# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import atexit
import os
import random
import subprocess
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg


def add_rsl_rl_args(parser: argparse.ArgumentParser):
    """Add RSL-RL arguments to the parser.

    Args:
        parser: The parser to add the arguments to.
    """
    # create a new argument group
    arg_group = parser.add_argument_group("rsl_rl", description="Arguments for RSL-RL agent.")
    # -- experiment arguments
    arg_group.add_argument(
        "--experiment_name", type=str, default=None, help="Name of the experiment folder where logs will be stored."
    )
    arg_group.add_argument("--run_name", type=str, default=None, help="Run name suffix to the log directory.")
    arg_group.add_argument(
        "--run_dir",
        type=str,
        default=None,
        help="Exact run folder name under the experiment dir (no timestamp). Lets batched training write every "
        "batch to one folder.",
    )
    # -- load arguments
    arg_group.add_argument("--resume", action="store_true", default=False, help="Whether to resume from a checkpoint.")
    arg_group.add_argument("--load_run", type=str, default=None, help="Name of the run folder to resume from.")
    arg_group.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file to resume from.")
    # -- logger arguments
    arg_group.add_argument(
        "--logger", type=str, default=None, choices={"wandb", "tensorboard", "neptune"}, help="Logger module to use."
    )
    arg_group.add_argument(
        "--log_project_name", type=str, default=None, help="Name of the logging project when using wandb or neptune."
    )


def parse_rsl_rl_cfg(task_name: str, args_cli: argparse.Namespace) -> RslRlBaseRunnerCfg:
    """Parse configuration for RSL-RL agent based on inputs.

    Args:
        task_name: The name of the environment.
        args_cli: The command line arguments.

    Returns:
        The parsed configuration for RSL-RL agent based on inputs.
    """
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    # load the default configuration
    rslrl_cfg: RslRlBaseRunnerCfg = load_cfg_from_registry(task_name, "rsl_rl_cfg_entry_point")
    rslrl_cfg = update_rsl_rl_cfg(rslrl_cfg, args_cli)
    return rslrl_cfg


def update_rsl_rl_cfg(agent_cfg: RslRlBaseRunnerCfg, args_cli: argparse.Namespace):
    """Update configuration for RSL-RL agent based on inputs.

    Args:
        agent_cfg: The configuration for RSL-RL agent.
        args_cli: The command line arguments.

    Returns:
        The updated configuration for RSL-RL agent based on inputs.
    """
    # override the default configuration with CLI arguments
    if hasattr(args_cli, "seed") and args_cli.seed is not None:
        # randomly sample a seed if seed = -1
        if args_cli.seed == -1:
            args_cli.seed = random.randint(0, 10000)
        agent_cfg.seed = args_cli.seed
    if args_cli.resume is not None:
        agent_cfg.resume = args_cli.resume
    if args_cli.load_run is not None:
        agent_cfg.load_run = args_cli.load_run
    if args_cli.checkpoint is not None:
        agent_cfg.load_checkpoint = args_cli.checkpoint
    if args_cli.run_name is not None:
        agent_cfg.run_name = args_cli.run_name
    if args_cli.logger is not None:
        agent_cfg.logger = args_cli.logger
    # set the project name for wandb and neptune
    if agent_cfg.logger in {"wandb", "neptune"} and args_cli.log_project_name:
        agent_cfg.wandb_project = args_cli.log_project_name
        agent_cfg.neptune_project = args_cli.log_project_name

    return agent_cfg


def with_hydra_log_dir(hydra_args: list[str]) -> list[str]:
    """Send Hydra's per-launch working dir to ``logs/hydra/<date>/<time>`` instead of a top-level ``outputs/``.

    Hydra otherwise creates ``outputs/<date>/<time>/`` in the CWD on every launch (each holding only a hydra.log).
    An explicit ``hydra.run.dir=...`` from the caller wins.
    """
    if any(a.startswith("hydra.run.dir=") for a in hydra_args):
        return hydra_args
    return [*hydra_args, "hydra.run.dir=logs/hydra/${now:%Y-%m-%d}/${now:%H-%M-%S}"]


# -- live camera window (src/common/camera_viewer.py) ----------------------------------------------------------------
def add_camera_feed_args(parser: argparse.ArgumentParser):
    """Add the flags that publish a robot's camera image to the live viewer window (play and training)."""
    group = parser.add_argument_group("camera_feed", description="Live camera window (RGB + depth).")
    group.add_argument(
        "--camera_feed",
        action="store_true",
        default=False,
        help="Publish the depth camera's image (and RGB on the rtx backend) and open the viewer window. Needs a "
        "task with a depth camera. RGB also needs --depth_backend rtx.",
    )
    group.add_argument("--camera_env", type=int, default=0, help="Robot shown first; the window's dropdown changes it.")
    group.add_argument("--camera_feed_hz",
        type=float,
        default=50.0,
        help="Frames published per second of sim time. The sim steps at 50 Hz, so 50 is every step (the most there "
        "is); lower it to cut the per-step copy to the CPU in a training run.",)
    group.add_argument(
        "--camera_feed_raw",
        action="store_true",
        default=False,
        help="Show the clean render. By default the depth panel shows the image through the D435 sensor model (noise, "
        "holes), so it can be compared with RealSense Viewer.",
    )
    group.add_argument(
        "--camera_feed_dir", type=str, default="/tmp/camera_feed", help="Folder the sim and the viewer share."
    )


def camera_viewer_command(directory: str) -> list[str]:
    # The absolute system python: Isaac Sim's own Python has no tkinter (see manual_command_slider.py).
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_viewer.py")
    return ["/usr/bin/python3", script, "--camera_feed_dir", directory]


def camera_viewer_env(environ: dict) -> dict:
    """The environment for the viewer: Isaac Sim's PYTHONPATH/LD_LIBRARY_PATH would break the system python."""
    return {k: v for k, v in environ.items() if k not in ("PYTHONPATH", "LD_LIBRARY_PATH")}


def launch_camera_viewer(directory: str):
    """Start the viewer window; None (with the command to run by hand) when there is no display to open it on."""
    command = camera_viewer_command(directory)
    if not os.environ.get("DISPLAY"):
        print(f"[INFO] camera feed: no DISPLAY here, so no window was opened. Frames are published to {directory}; "
              f"on a machine with a display run: {' '.join(command)}")
        return None
    proc = subprocess.Popen(command, env=camera_viewer_env(dict(os.environ)))
    atexit.register(proc.terminate)
    print(f"[INFO] camera feed: viewer window opened, reading {directory}")
    return proc


def wrap_camera_feed(env, args: argparse.Namespace):
    """Wrap ``env`` so it publishes its camera feed when --camera_feed is set; open the viewer window. No-op otherwise."""
    if not args.camera_feed:
        return env
    from quadruped_go2_locomotion.camera_feed_wrapper import CameraFeedWrapper

    env = CameraFeedWrapper(
        env, args.camera_feed_dir, hz=args.camera_feed_hz, initial_env=args.camera_env, raw=args.camera_feed_raw
    )
    launch_camera_viewer(args.camera_feed_dir)
    return env
