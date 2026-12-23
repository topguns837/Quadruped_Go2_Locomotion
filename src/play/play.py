# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

# local imports
# cli_args lives in src/common (shared by training, play and eval)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import cli_args  # isort: skip
import model_paths  # isort: skip
import policy_interface  # isort: skip
import policy_manifest  # isort: skip
import profile_args  # isort: skip
import terrain_play  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--deploy_profile",
    type=str,
    default=None,
    help=(
        "A src/deploy/profiles/ name or YAML path: play the model it points at (unless --checkpoint or a logs flag "
        "selects another) and report where its settings differ from what that model was trained with."
    ),
)
parser.add_argument(
    "--profile",
    type=str,
    default=None,
    help=(
        "A src/training/profiles/ name or YAML path: play that profile's run with its task and, for a depth profile, "
        "its camera. --task, --checkpoint and Hydra overrides given here win."
    ),
)
parser.add_argument(
    "--manual_commands",
    action="store_true",
    default=False,
    help=(
        "Set an exact [lin_vel_x, lin_vel_y, ang_vel_z, pitch, lean, height] command via a slider window "
        "(auto-launched) instead of the policy's usual random commands, without closing the Isaac Sim window."
    ),
)
parser.add_argument(
    "--command_file",
    type=str,
    default="/tmp/manual_command.json",
    help="Path the manual-command slider window and this script agree on (see --manual_commands).",
)
parser.add_argument(
    "--trace_out",
    type=str,
    default=None,
    help=(
        "Diagnostic: write a per-step .npz trace (policy obs, raw action, root/joint state, torque, foot "
        "forces) of env 0 at a fixed ZERO command (no slider needed) and exit after --trace_steps steps. "
        "Same fields as sim2sim_mujoco.py --trace_out; compare with src/sim2sim/compare_traces.py. Off by default."
    ),
)
parser.add_argument("--trace_steps", type=int, default=1100, help="Control steps to record with --trace_out.")
parser.add_argument(
    "--scenario",
    type=str,
    default=None,
    help=(
        "With --trace_out: replay a scenario YAML (src/sim2sim/scenarios/*.yaml, or a schedule written by "
        "src/sim2sim/random_commands.py / sim2sim_mujoco.py --save_scenario) as fixed-command segments instead of a "
        "zero command, so the trace can be compared with the MuJoCo run of the same file. The run lasts exactly "
        "the scenario's length (--trace_steps is ignored) and episode timeouts are disabled, so only falls reset."
    ),
)
parser.add_argument(
    "--trace_deterministic_reset",
    action="store_true",
    default=False,
    help=(
        "With --trace_out: start from the exact default pose with zero velocity (disables the reset-time "
        "random base pose/velocity and x0.5-1.5 joint scaling), matching how sim2sim starts."
    ),
)
parser.add_argument(
    "--live_plot",
    action="store_true",
    default=False,
    help=(
        "Log per-step commanded-vs-actual velocity/pitch/lean, plus actual-vs-default-stance height, to a "
        "TensorBoard file under logs/play_dashboard/, viewable live with "
        "src/common/live_dashboard.py --logdir logs/play_dashboard."
    ),
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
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
parser.add_argument(
    "--terrain", type=str, default=None,
    help="Rough tasks: put every robot on this terrain type and keep it there (a shape such as `steps` = all its variants, or an "
    "exact label such as `steps_up`; `--list_terrains` prints them). Robots are spread over the difficulty rows unless "
    "--terrain_row is given.",
)
parser.add_argument(
    "--terrain_row", type=int, default=None,
    help="With --terrain: put every robot on this difficulty row (0 = easiest) instead of spreading them over all rows.",
)
parser.add_argument(
    "--list_terrains", action="store_true", default=False,
    help="Print the names --terrain accepts for this task's terrain mix and exit (still starts Isaac Sim for a few seconds).",
)
parser.add_argument(
    "--show_heightmap", action="store_true", default=False,
    help="Draw the sample points of the privileged terrain heightmap under robot 0 (blue = ground lower than a normal stance "
    "expects, green = level, red = higher). On by default in the -Rough-Vision-Play task.",
)
parser.add_argument(
    "--no_heightmap", action="store_true", default=False,
    help="Do not draw the heightmap sample points (they are on by default in the -Rough-Vision-Play task).",
)
# append live camera window arguments
cli_args.add_camera_feed_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
try:
    sys.argv[1:] = profile_args.expand(sys.argv[1:])
except profile_args.ProfileArgError as e:
    parser.error(str(e))
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video, or to show the camera feed
if args_cli.video or args_cli.camera_feed:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + cli_args.with_hydra_log_dir(hydra_args)

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Enable the Camera Inspector tool (Tools -> Sensors -> Camera Inspector) by default, so it doesn't need
# to be manually turned on via Window -> Extensions every session. Harmless to enable even headless (it's
# a GUI panel; it just won't be visible with no window), so no args_cli.headless gate needed.
import omni.kit.app  # noqa: E402

if not args_cli.headless:
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
        "isaacsim.util.camera_inspector", True
    )

"""Rest everything follows."""

import atexit
import json
import os
import subprocess
import threading
import time
from datetime import datetime

import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

import isaaclab.utils.math as math_utils
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

import quadruped_go2_locomotion  # noqa: F401
from quadruped_go2_locomotion.agents.actor_critic_depth import register_with_runner
from quadruped_go2_locomotion.terrains import terrain_config as tcfg


def _manual_command_file_poll_loop(cmd_term, path: str, poll_interval: float = 0.1):
    """Polls `path` (written by src/common/manual_command_slider.py, a separate process) for changes and
    applies them to cmd_term, without blocking the main thread's simulation/render loop.

    Tolerates the file not existing yet (slider window hasn't started/written its first value yet) and
    transient malformed reads (a torn read racing the slider's write, despite it writing atomically via
    temp-file + os.replace) by simply retrying next poll -- never raises, never stops the loop.
    """
    last_mtime = None
    while True:
        try:
            mtime = os.path.getmtime(path)
            if mtime != last_mtime:
                with open(path) as f:
                    data = json.load(f)
                values = [
                    data["lin_vel_x"],
                    data["lin_vel_y"],
                    data["ang_vel_z"],
                    data["pitch"],
                    data["lean"],
                ]
                if data.get("height") is not None:  # optional: an older slider writes no height
                    values.append(data["height"])
                cmd_term.set_manual_command(values)
                last_mtime = mtime
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            pass
        time.sleep(poll_interval)


def _log_live_plot(writer, env, target_height: float):
    """Logs one step's commanded vs. actual [lin_vel_x, lin_vel_y, ang_vel_z, pitch, lean] for env 0 to
    `writer`, using the exact tag names src/common/live_dashboard.py's PANELS already expects
    (Metrics/base_velocity/{cmd,actual}_*) -- no dashboard changes needed to read this.

    Height has no command component any more (see mdp/commands.py's module docstring): `target_height` is
    the fixed value RewardsCfg.height_penalty holds the robot near (passed in by the caller, which reads it
    from env_cfg, rather than hard-coding it here a second time), logged as `cmd_height` purely so the
    existing "Height: commanded vs actual" dashboard panel stays meaningful.

    Unlike mdp/commands.py's training-time metrics, these are instantaneous per-step values, not
    accumulated over a resample cycle: play is "watch one robot," so there's no per-episode aggregation to
    get right or wrong here, just the current value at each step.
    """
    cmd = env.unwrapped.command_manager.get_command("base_velocity")[0]
    robot = env.unwrapped.scene["robot"]
    lean, pitch, _ = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[0:1])
    step = env.unwrapped.common_step_counter

    writer.add_scalar("Metrics/base_velocity/cmd_lin_vel_x", cmd[0].item(), step)
    writer.add_scalar("Metrics/base_velocity/actual_lin_vel_x", robot.data.root_lin_vel_b[0, 0].item(), step)
    writer.add_scalar("Metrics/base_velocity/cmd_lin_vel_y", cmd[1].item(), step)
    writer.add_scalar("Metrics/base_velocity/actual_lin_vel_y", robot.data.root_lin_vel_b[0, 1].item(), step)
    writer.add_scalar("Metrics/base_velocity/cmd_ang_vel_z", cmd[2].item(), step)
    writer.add_scalar("Metrics/base_velocity/actual_ang_vel_z", robot.data.root_ang_vel_b[0, 2].item(), step)
    writer.add_scalar("Metrics/base_velocity/cmd_pitch", cmd[3].item(), step)
    writer.add_scalar("Metrics/base_velocity/actual_pitch", pitch.item(), step)
    writer.add_scalar("Metrics/base_velocity/cmd_lean", cmd[4].item(), step)
    writer.add_scalar("Metrics/base_velocity/actual_lean", lean.item(), step)
    writer.add_scalar("Metrics/base_velocity/cmd_height", target_height, step)
    writer.add_scalar("Metrics/base_velocity/actual_height", robot.data.root_pos_w[0, 2].item(), step)
    writer.flush()


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # the Rough tasks have a tile grid (terrain.yaml / the profile's terrain file): --terrain picks tiles of it
    terrain_mix = None
    if getattr(env_cfg, "terrain_config", None) is not None:
        terrain_mix = tcfg.load(env_cfg.terrain_config)
    if args_cli.list_terrains:
        if terrain_mix is None:
            raise SystemExit(f"{args_cli.task} has no terrain grid; use a Quadruped-Locomotion-Go2-Rough[-Vision]-Play task.")
        print(f"[INFO] --terrain accepts: {', '.join(terrain_play.available_names(terrain_mix.columns))}")
        print(f"[INFO] difficulty rows 0..{terrain_mix.rows - 1} (--terrain_row N pins one)")
        return
    terrain_tiles = None
    if args_cli.terrain is not None:
        if terrain_mix is None:
            raise SystemExit(f"--terrain needs a Rough task (Quadruped-Locomotion-Go2-Rough[-Vision]-Play); {args_cli.task} has no terrain grid.")
        try:
            terrain_cols = terrain_play.resolve_terrain(args_cli.terrain, terrain_mix.columns)
        except ValueError as error:
            raise SystemExit(str(error)) from None
        if args_cli.terrain_row is not None and not 0 <= args_cli.terrain_row < terrain_mix.rows:
            raise SystemExit(f"--terrain_row {args_cli.terrain_row} is outside the grid (rows 0..{terrain_mix.rows - 1})")
        terrain_rows = [args_cli.terrain_row] if args_cli.terrain_row is not None else list(range(terrain_mix.rows))
        terrain_tiles = terrain_play.spread_assignment(terrain_cols, terrain_rows, env_cfg.scene.num_envs)
        env_cfg.curriculum.terrain_levels = None  # robots stay on the tiles chosen here
    # heightmap sample points: on in the vision play task unless asked off, off elsewhere unless asked on
    if getattr(env_cfg.observations, "terrain", None) is not None:
        show = args_cli.show_heightmap or (not args_cli.no_heightmap and "Vision" in args_cli.task)
        env_cfg.observations.terrain.heightmap.params["show_markers"] = bool(show) and not args_cli.no_heightmap
        env_cfg.observations.terrain.heightmap.params["marker_envs"] = min(env_cfg.scene.num_envs, 16)  # every robot's points
        if show and not args_cli.no_heightmap:
            print("[INFO] heightmap markers on: 6 cm balls on the ground under each robot (blue lower, green level, red higher)")

    # which checkpoint: the latest committed model unless a file, directory or logs/ run is asked for (model_paths.py)
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    else:
        resume_path = retrieve_file_path(model_paths.resolve_from_cli(args_cli, agent_cfg, hydra_args))

    # export, videos and diagnostics go here; a committed model under models/ is never written into
    log_dir = model_paths.output_dir(os.path.abspath(resume_path))
    print(f"[INFO] Playing checkpoint: {resume_path}")
    print(f"[INFO] Output directory:   {log_dir}")

    # input layer, gains and action scale as the model was trained (params/env.yaml beside it)
    profile = model_paths.deploy_profile_path(args_cli.deploy_profile) if args_cli.deploy_profile else None
    policy_interface.configure(os.path.abspath(resume_path), env_cfg, agent_cfg, hydra_args, deploy_profile=profile)

    if args_cli.trace_out and args_cli.trace_deterministic_reset:
        env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
        env_cfg.events.reset_base.params["velocity_range"] = {
            k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        print("[INFO] trace: deterministic reset (default pose, zero velocity).")

    if args_cli.scenario:
        if not args_cli.trace_out:
            raise SystemExit("--scenario needs --trace_out (it replays the scenario while recording the trace).")
        # A 40 s episode timeout would reset the robot mid-schedule and be mistaken for a fall: only falls reset.
        env_cfg.episode_length_s = 1.0e6

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # publish the camera image for the live viewer window (--camera_feed)
    env = cli_args.wrap_camera_feed(env, args_cli)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    mismatch = policy_interface.dimension_error(
        resume_path, env.unwrapped.observation_manager.group_obs_dim, agent_cfg.to_dict()["obs_groups"]
    )
    if mismatch:
        policy_interface.exit_with_error(mismatch)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # the depth policies are not RSL-RL classes: let the runner find them by name (as train.py does)
    register_with_runner()
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    if policy_interface.critic_differs(
        resume_path, env.unwrapped.observation_manager.group_obs_dim, agent_cfg.to_dict()["obs_groups"]
    ):
        print("[INFO]: the checkpoint's critic reads other inputs than this environment builds; loading the actor only")
        policy_interface.load_actor_only(runner, resume_path)
    else:
        runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    if args_cli.zero_depth or args_cli.shuffle_depth:
        policy = policy_interface.ablate_depth(
            policy, args_cli.ablate_group or agent_cfg.to_dict()["policy"].get("depth_group", "depth"),
            "zero" if args_cli.zero_depth else "shuffle",
        )
        print(f"[INFO] ablation of group {args_cli.ablate_group or 'depth'}: the policy sees {'zeros' if args_cli.zero_depth else 'another robot'}'s values")

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit. Isaac Lab's exporter only knows a plain actor (and an RNN over all of its inputs): a depth policy
    # (CNN/features -> GRU -> [proprio | h] -> MLP) would export wrongly, so it is skipped until the deploy path exists.
    if getattr(policy_nn, "depth_group", None) is not None:
        print("[INFO] export skipped: the depth policy is not supported by the JIT/ONNX exporter yet")
    else:
        export_model_dir = os.path.join(log_dir, "exported")
        export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
        export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")
        depth_cfg = getattr(env_cfg, "depth", None)
        policy_manifest.write(
            os.path.join(export_model_dir, "policy.pt"),
            checkpoint=os.path.basename(resume_path),
            depth=depth_cfg.to_dict() if depth_cfg is not None else None,
            git_commit=policy_manifest.git_commit(),
        )

    if args_cli.manual_commands:
        cmd_term = env.unwrapped.command_manager.get_term("base_velocity")
        cmd_term.enable_manual_override()
        threading.Thread(
            target=_manual_command_file_poll_loop, args=(cmd_term, args_cli.command_file), daemon=True
        ).start()
        # Slider window is a separate process on the plain system python3 (never isaaclab -p) -- Isaac
        # Sim's bundled Python has no tkinter. See docker/Dockerfile's note next to the python3-tk install.
        # Absolute path, not just "python3": this container's own ~/.bashrc aliases the bare name to Isaac
        # Sim's python for interactive shells (see docker/Dockerfile's `alias python3=...` line). subprocess
        # bypasses shell aliases either way (no shell involved), but using the absolute path here keeps
        # this call and the manual-relaunch instructions below consistent with each other.
        common_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common")
        slider_script = os.path.join(common_dir, "manual_command_slider.py")
        # subprocess.Popen inherits the full parent environment by default, including PYTHONPATH/
        # LD_LIBRARY_PATH set by /isaac-sim/setup_python_env.sh to point at Isaac Sim's *own* Python 3.11
        # stdlib/site-packages/libs. Left in place, the system python3 spawned below picks up that 3.11
        # PYTHONPATH ahead of its own stdlib and crashes on a compiled-extension ABI mismatch
        # ("AssertionError: SRE module mismatch", confirmed directly). Stripping these two vars lets it use
        # its own, correct sys.path and shared libraries instead.
        slider_env = os.environ.copy()
        slider_env.pop("PYTHONPATH", None)
        slider_env.pop("LD_LIBRARY_PATH", None)
        slider_proc = subprocess.Popen(
            ["/usr/bin/python3", slider_script, "--command_file", args_cli.command_file], env=slider_env
        )
        atexit.register(slider_proc.terminate)
        print(f"[INFO] Manual command mode: slider window launched (writing to {args_cli.command_file}).")

    trace = None
    if args_cli.trace_out:
        import numpy as np

        if not args_cli.manual_commands:
            cmd_term = env.unwrapped.command_manager.get_term("base_velocity")
            cmd_term.enable_manual_override()
            cmd_term.set_manual_command([0.0, 0.0, 0.0, 0.0, 0.0])
        trace = {k: [] for k in ("obs", "action", "target", "joint_pos", "joint_vel", "torque", "root_pos",
                                 "root_quat", "lin_vel_origin_b", "lin_vel_com_b", "ang_vel_b", "foot_force",
                                 "command", "done", "fell")}
        scenario_cmds = None
        if args_cli.scenario:
            import yaml

            _dt = env.unwrapped.step_dt
            scenario_cmds = []
            for _seg in yaml.safe_load(open(args_cli.scenario))["segments"]:
                _cmd = [float(v) for v in _seg["command"]]
                if len(_cmd) != 5:
                    raise ValueError(f"scenario segment {_seg['name']!r}: command must have 5 values")
                scenario_cmds += [_cmd] * round(float(_seg["duration"]) / _dt)
            args_cli.trace_steps = len(scenario_cmds)
            cmd_term.set_manual_command(scenario_cmds[0])
            print(f"[INFO] trace: replaying scenario {args_cli.scenario} ({len(scenario_cmds)} steps)")
        _robot = env.unwrapped.scene["robot"]
        _sensor = env.unwrapped.scene["contact_forces"]
        _foot_ids = [_sensor.body_names.index(n) for n in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")]
        _view = _robot.root_physx_view
        _phys = {
            "phys_dof_max_velocity": _view.get_dof_max_velocities()[0].cpu().numpy(),
            "phys_dof_armature": _view.get_dof_armatures()[0].cpu().numpy(),
            "phys_dof_friction": _view.get_dof_friction_coefficients()[0].cpu().numpy(),
            "phys_dof_stiffness": _view.get_dof_stiffnesses()[0].cpu().numpy(),
            "phys_dof_damping": _view.get_dof_dampings()[0].cpu().numpy(),
            "phys_dof_max_force": _view.get_dof_max_forces()[0].cpu().numpy(),
            "phys_dof_limits": _view.get_dof_limits()[0].cpu().numpy(),
            "phys_body_masses": _view.get_masses()[0].cpu().numpy(),
        }
        print("[INFO] trace: PhysX dof max velocity (rad/s):", _phys["phys_dof_max_velocity"])
        print("[INFO] trace: PhysX dof armature:", _phys["phys_dof_armature"])
        print(f"[INFO] trace: recording {args_cli.trace_steps} steps at zero command to {args_cli.trace_out}")

    live_plot_writer = None
    if args_cli.live_plot:
        from torch.utils.tensorboard import SummaryWriter

        live_plot_dir = os.path.join("logs", "play_dashboard", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        live_plot_writer = SummaryWriter(log_dir=live_plot_dir)
        print(f"[INFO] Live plot logging to: {live_plot_dir}")
        # Read once, not re-read every step: the fixed target height height_penalty holds the robot near
        # (see RewardsCfg.height_penalty in env_cfg.py).
        live_plot_target_height = env_cfg.rewards.height_penalty.params["target_height"]

    dt = env.unwrapped.step_dt

    # --terrain: move every robot onto its chosen tile, then reset so they actually start there
    if terrain_tiles is not None:
        levels, types = terrain_tiles
        terrain_play.place_envs(env.unwrapped, levels, types)
        env.reset()
        labels = terrain_play.column_labels(terrain_mix)
        shown = sorted({(levels[i], labels[types[i]]) for i in range(len(levels))})
        print(f"[INFO] --terrain {args_cli.terrain}: {len(levels)} robots on {sorted({lab for _, lab in shown})}, "
              f"rows {sorted({r for r, _ in shown})}")

    # reset environment
    obs = env.get_observations()
    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            if trace is not None and scenario_cmds is not None:
                _i = len(trace["obs"])
                if _i == 0 or scenario_cmds[_i] != scenario_cmds[_i - 1]:
                    cmd_term.set_manual_command(scenario_cmds[_i])
                    # the observation computed at the end of the last step still holds the previous command
                    obs = env.get_observations()
            # agent stepping
            actions = policy(obs)
            if trace is not None:
                _obs_in = obs["policy"][0].detach().cpu().numpy().copy()
                _act = actions[0].detach().cpu().numpy().copy()
            # env stepping
            obs, _, dones, _ = env.step(actions)
            if trace is not None:
                _d = _robot.data
                trace["obs"].append(_obs_in)
                trace["action"].append(_act)
                trace["target"].append(_d.joint_pos_target[0].cpu().numpy().copy())
                trace["joint_pos"].append(_d.joint_pos[0].cpu().numpy().copy())
                trace["joint_vel"].append(_d.joint_vel[0].cpu().numpy().copy())
                trace["torque"].append(_d.applied_torque[0].cpu().numpy().copy())
                trace["root_pos"].append(_d.root_pos_w[0].cpu().numpy().copy())
                trace["root_quat"].append(_d.root_quat_w[0].cpu().numpy().copy())
                trace["lin_vel_origin_b"].append(_d.root_link_lin_vel_b[0].cpu().numpy().copy())
                trace["lin_vel_com_b"].append(_d.root_com_lin_vel_b[0].cpu().numpy().copy())
                trace["ang_vel_b"].append(_d.root_ang_vel_b[0].cpu().numpy().copy())
                _f = _sensor.data.net_forces_w[0, _foot_ids].norm(dim=-1)
                trace["foot_force"].append(_f.cpu().numpy().copy())
                trace["command"].append(
                    env.unwrapped.command_manager.get_command("base_velocity")[0, :5].cpu().numpy().copy()
                )
                trace["done"].append(float(dones[0].item()))
                # a real fall (base/arm touched the ground), as opposed to a timeout reset
                trace["fell"].append(float(env.unwrapped.termination_manager.terminated[0].item()))
                if len(trace["obs"]) >= args_cli.trace_steps:
                    break
            # reset recurrent states for episodes that have terminated
            policy_nn.reset(dones)
        if live_plot_writer is not None:
            _log_live_plot(live_plot_writer, env, live_plot_target_height)
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    if trace is not None and trace["obs"]:
        np.savez_compressed(
            args_cli.trace_out,
            dt=dt,
            joint_names=np.array(list(env.unwrapped.scene["robot"].data.joint_names), dtype=str),
            **_phys,
            **{k: np.stack(v) for k, v in trace.items()},
        )
        print(f"[INFO] trace: wrote {len(trace['obs'])} steps to {args_cli.trace_out}")

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
