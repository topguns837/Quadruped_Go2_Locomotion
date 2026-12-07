#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Opens a freshly (re)created project container with a tmux session ready
# for Isaac Lab work: one window per common task, each with its command already
# typed into the pane but NOT executed. Press Enter on whichever one you want,
# or edit it first.
#
#   window       pre-typed command (all paths are relative to the repo root, src/<stage>/...)
#   list-envs    src/env/tools/list_envs.py                  -> prints the registered Quadruped-Locomotion-Go2 tasks
#   train        src/training/train.sh --profile obs_stacking_with_height   (weak GPU: 1-env GUI watch run)
#   play         src/play/play.py --manual_commands --live_plot   (+ live dashboard panes)
#   hardware     src/deploy/deploy_real.py --deploy_profile go2_obs_stacking --safety_profile confident --dry_run
#                (+ read-only preflight_check.py pane). --dry_run is deliberate: edit the NIC, then remove it.
#   sim2sim      src/sim2sim/sim2sim_mujoco.py --config src/deploy/profiles/go2_obs_stacking.yaml (+ Isaac-vs-MuJoCo eval)
#
# To change which policy / training recipe the windows use, edit the *_CMD variables below (profile names live in
# src/training/profiles/ and src/deploy/profiles/).
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

recreate_container

# On a constrained GPU, use a small env count, a lighter rendering preset,
# a smaller terrain grid, and the hang-safe static play camera (see the
# NOTE next to ViewerCfg in env_cfg.py for why that
# camera override exists). A capable machine gets none of this: the task's
# own defaults (1024 envs for train, 50 for play) and the original terrain
# grid/camera apply untouched. The terrain/viewer overrides use Hydra's
# `env.<dotted.path>=<value>` CLI syntax (verified against
# isaaclab_tasks/utils/hydra.py: the Hydra config root is a plain
# {"env": ..., "agent": ...} dict, so overriding existing fields this way
# needs no `+` prefix; a wrong path fails fast with "Key '...' is not in
# struct" rather than silently doing nothing).
if is_weak_gpu; then
    # Weak GPU: watch training in a Isaac Sim window with 1 environment on a small cached terrain. Same entry point as a
    # real run (train.sh reads the profile); --gui, --num_envs and --rendering_mode are the only differences, and the
    # profile's live graphs (dashboard + feh) start by themselves.
    TRAIN_CMD="bash src/training/train.sh --profile obs_stacking_with_height_single_phase --gui --num_envs 1 --rendering_mode performance env.scene.terrain.terrain_generator.num_rows=3 env.scene.terrain.terrain_generator.num_cols=5 env.scene.terrain.terrain_generator.use_cache=True"
    PLAY_ARGS="--num_envs 1 --rendering_mode performance env.scene.terrain.terrain_generator.num_rows=3 env.scene.terrain.terrain_generator.num_cols=5 env.scene.terrain.terrain_generator.use_cache=True env.viewer.origin_type=env"
else
    # Real training is PROFILE-DRIVEN: src/training/profiles/obs_stacking_with_height.yaml defines the phases, iterations,
    # batching, disturbances and reward weights as a complete, auditable snapshot (6-frame observation stack, height
    # command, kp/kd 50/1.0, 10 Hz joint_vel EMA, yaw rebalance). Edit that file, or pass a different --profile, to
    # change the run; a trailing `key=value` still overrides per-run and --num_envs/--seed override all phases. It
    # trains FROM SCRATCH (the 288-dim stacked actor cannot resume a single-frame checkpoint). See
    # src/training/train.sh / src/training/train_profile.py; append --dry_run to print the per-phase commands only.
    TRAIN_CMD="bash src/training/train.sh --profile obs_stacking_with_height"
    PLAY_ARGS=""
fi

# Play and eval default to the latest committed model (models/), typed out in full so it is visible and editable.
# For a run you trained yourself, replace the path with `logs` (newest local run; add --experiment_name <name> for a
# profile other than the default, e.g. go2_obs_stacking_with_height_single_phase), or with any file or run folder.
# -I: ignore PYTHONPATH & co. from the calling shell (ROS, Isaac Sim), which can break the system python3.
if LATEST_MODEL="$(python3 -I "${REPO_ROOT}/src/common/model_paths.py" latest)"; then
    CHECKPOINT_ARG="--checkpoint ${LATEST_MODEL}"
else
    echo "WARNING: could not find the latest committed model; play/eval commands are typed without --checkpoint." >&2
    CHECKPOINT_ARG=""
fi

PLAY_CMD="isaaclab -p src/play/play.py --task=Quadruped-Locomotion-Go2-Play ${PLAY_ARGS} ${CHECKPOINT_ARG} --manual_commands --live_plot"

# live_dashboard.py's default matplotlib backend crashes in this container (no working Qt/GTK binding --
# see docker/Dockerfile's note next to the feh apt install), so it runs in --output mode: periodically
# saves a PNG instead of opening a window, and feh --reload displays that PNG, auto-refreshing on the
# same interval. --logdir points at the experiment root, not one specific run, so it always picks up
# whichever run is most recently modified.
# Training needs no pane for this: the training profile's `dashboard` / `viewer` params make train.sh start the live
# graphs (and feh) itself at the start of every batch.

# Same live-dashboard setup as training's, but reading play.py's --live_plot output instead (a separate
# TensorBoard log under logs/play_dashboard/, written only when --live_plot is on -- see play.py). Same
# script; --exclude-panels/--y-range-multiplier default to "show everything, tight fit", so the other windows are
# unaffected by these -- they are only passed here:
#   --max-points 500: play logs per physics step, not per training iteration, so the default 100-point
#     window is only ~2s of history; 500 gives a much more readable rolling window.
#   --exclude-panels: reward/episode-length/tracking-error are training concepts play.py never logs, so
#     they'd just render as blank panels -- explicitly dropped instead.
#   --y-range-multiplier 2.0: doubles each panel's y-axis range around its tight auto-fit, for more visual
#     headroom comparing the (usually flat) commanded line against the noisier actual line.
# Single-quotes (not escaped double-quotes) around the panel list below are deliberate: this string passes
# through host-level variable expansion, then a tmux send-keys splice, before finally being typed into the
# pane and parsed by ITS shell -- single-quoting survives that whole chain without premature quote-closing,
# where escaped double-quotes would have broken partway through (verified directly).
PLAY_DASHBOARD_CMD="isaaclab -p src/common/live_dashboard.py --logdir logs/play_dashboard --output /tmp/play_dashboard.png --max-points 500 --exclude-panels 'Mean reward,Mean episode length,Velocity tracking error' --y-range-multiplier 2.0"
PLAY_VIEW_CMD="feh --scale-down --reload 0.5 /tmp/play_dashboard.png"

# Real-hardware deployment (see src/deploy/README.md, src/deploy/deploy_real.py). Unlike TRAIN_CMD/PLAY_CMD this does NOT
# use the `isaaclab -p` wrapper -- deploy_real.py never touches pxr/Omniverse/SimulationApp, so launching
# the full Kit app would be pure waste (slow startup, unneeded GPU/rendering init). It's run directly under
# Isaac Sim's bundled Python instead, which already has torch/tensorboard without launching Kit (same
# interpreter this session's TensorBoard log-reading checks used) -- only unitree_sdk2py needs installing
# into it separately (see deploy_real.py's own module docstring).
#
# --dry_run is deliberately the pre-typed default -- this command is one Enter-press away from powering
# real motors once --network_interface and --dry_run are edited out, so it must never be pre-filled ready
# to send real commands. REPLACE_WITH_NIC_NAME is a literal placeholder (e.g. "enp3s0", found via
# `ifconfig` after connecting the Ethernet cable to the robot per src/deploy/README.md Stage 0) -- replace it before
# removing --dry_run. Deliberately NOT wrapped in <angle brackets>: those are shell redirection operators
# when unquoted, and this string is typed directly into the pane's own shell -- confirmed directly that
# `<FILL_IN_NIC>` silently drops --manual_commands from the command line (swallowed as a redirect target)
# and fails on a missing "FILL_IN_NIC" input file, instead of erroring obviously. A bare placeholder word
# has no such failure mode. network_mode: host (docker-compose.yml) is what makes binding a specific host
# NIC from inside this container possible at all.
# Two orthogonal profiles: --deploy_profile go2_obs_stacking = src/deploy/profiles/go2_obs_stacking.yaml, the WHOLE policy
# recipe (history_length=6 observation stack, kp/kd 50/1.0, joint_vel_filter_hz=10, policy_path = the trained
# obs_stacking export; use go2_locomotion for the single-frame kp40 policy, history_length=1). --safety_profile
# confident (src/deploy/configs/safety_profiles.yaml) gives the startup ramp hold_kp=60 + lift_calf_tether_deg=25 (hold_kp 40 stalls the
# lift to default pose) plus the wider policy-loop tether/slew; the explicit --max_target_dev_deg overrides the
# profile's ramp tether per-value. NO --low_pass: the H=6 stacked policy with the 10 Hz joint_vel EMA is the principled
# fix for the ~25 Hz buzz, so the deploy action low-pass band-aid is no longer the default (re-add --low_pass only if a
# buzz still shows up). Swap to --safety_profile cautionary (slower slew) for the first touch of an unproven policy.
# --live_plot --live_dashboard make deploy_real.py start the dashboard and feh itself, so there is no separate
# dashboard or viewer pane for the hardware window.
HARDWARE_CMD="/workspace/isaaclab/_isaac_sim/python.sh src/deploy/deploy_real.py --deploy_profile go2_obs_stacking --network_interface enp2s0 --manual_commands --live_plot --live_dashboard --safety_profile confident --max_target_dev_deg 25 --dry_run"

# Tier-1 read-only pre-flight check (src/deploy/preflight_check.py) -- structurally incapable of publishing
# anything (no ChannelPublisher/LowCmd_ import in that file at all), so it's safe to run alongside
# HARDWARE_CMD without any risk of the two fighting over control. Same interpreter choice as HARDWARE_CMD
# (Isaac Sim's bundled Python directly, not `isaaclab -p`) for the same reason -- no Kit/SimulationApp
# involved.
#
# --live_dashboard auto-launches src/common/live_dashboard.py + feh as its own subprocesses (see
# preflight_check.py's launch_live_dashboard()) -- a live per-leg joint-angle graph just appears, no extra
# panes or commands needed for it. Those subprocesses are independent of this tmux grid entirely (feh opens
# its own window, same as every other VIEW_CMD in this file), so this pane alone is self-sufficient; it
# doesn't need (and doesn't use) a paired dashboard-gen/viewer pane the way HARDWARE_CMD's does.
PREFLIGHT_CMD="/workspace/isaaclab/_isaac_sim/python.sh src/deploy/preflight_check.py --network_interface enp2s0 --live_dashboard"

# MuJoCo sim2sim (src/sim2sim/sim2sim_mujoco.py, see src/sim2sim/README.md): runs an exported policy in MuJoCo with the
# same slider and dashboard as play/hardware. Isaac Sim's bundled Python directly, no Kit, same as HARDWARE_CMD.
# The Menagerie Go2 model is fetched on first use (gitignored, not baked into the image).
# --config src/deploy/profiles/go2_obs_stacking.yaml so sim2sim matches the stacked policy: history_length=6 and kp50/kd1.0 come from the
# config (no need for an explicit --history_length). Its policy_path must point at the trained obs_stacking export.
SIM2SIM_CMD="./src/sim2sim/fetch_go2_model.sh && /workspace/isaaclab/_isaac_sim/python.sh src/sim2sim/sim2sim_mujoco.py --config src/deploy/profiles/go2_obs_stacking.yaml --manual_commands --live_plot"
SIM2SIM_DASHBOARD_CMD="isaaclab -p src/common/live_dashboard.py --logdir logs/sim2sim_dashboard --output /tmp/sim2sim_dashboard.png --max-points 500 --exclude-panels 'Mean reward,Mean episode length,Velocity tracking error' --y-range-multiplier 2.0"
SIM2SIM_VIEW_CMD="feh --scale-down --reload 0.5 /tmp/sim2sim_dashboard.png"

# Isaac-vs-MuJoCo velocity-tracking comparison (src/play/eval_velocity_tracking.py): needs the full Kit
# runtime for the Isaac half, so `isaaclab -p`, unlike SIM2SIM_CMD above. It evaluates the same checkpoint as the
# play window (CHECKPOINT_ARG) and picks that model's deploy profile for the MuJoCo half by itself. Self-contained: no paired dashboard/viewer pane
# needed (it prints one report and exits), same reasoning as PREFLIGHT_CMD.
SIM2SIM_EVAL_CMD="isaaclab -p src/play/eval_velocity_tracking.py --headless ${CHECKPOINT_ARG}"

docker exec -it "${CONTAINER_NAME}" bash -lc '
  tmux new-session -d -s isaaclab -n list-envs
  tmux set-option -g history-limit 50000
  tmux send-keys -t isaaclab:list-envs "isaaclab -p src/env/tools/list_envs.py"
  tmux new-window -t isaaclab -n train
  tmux send-keys -t isaaclab:train "'"${TRAIN_CMD}"'"
  tmux select-pane -t isaaclab:train.0
  tmux new-window -t isaaclab -n play
  tmux send-keys -t isaaclab:play "'"${PLAY_CMD}"'"
  PLAY_DASH_PANE=$(tmux split-window -h -t isaaclab:play -P -F "#{pane_id}")
  tmux send-keys -t "$PLAY_DASH_PANE" "'"${PLAY_DASHBOARD_CMD}"'"
  PLAY_VIEW_PANE=$(tmux split-window -v -t "$PLAY_DASH_PANE" -P -F "#{pane_id}")
  tmux send-keys -t "$PLAY_VIEW_PANE" "'"${PLAY_VIEW_CMD}"'"
  tmux select-pane -t isaaclab:play.0
  tmux new-window -t isaaclab -n hardware
  HW_CMD_PANE=$(tmux display-message -p -t isaaclab:hardware -F "#{pane_id}")
  tmux send-keys -t "$HW_CMD_PANE" "'"${HARDWARE_CMD}"'"
  HW_PREFLIGHT_PANE=$(tmux split-window -v -t "$HW_CMD_PANE" -P -F "#{pane_id}")
  tmux send-keys -t "$HW_PREFLIGHT_PANE" "'"${PREFLIGHT_CMD}"'"
  tmux select-pane -t "$HW_CMD_PANE"
  tmux new-window -t isaaclab -n sim2sim
  tmux send-keys -t isaaclab:sim2sim "'"${SIM2SIM_CMD}"'"
  S2S_EVAL_PANE=$(tmux split-window -v -t isaaclab:sim2sim.0 -P -F "#{pane_id}")
  tmux send-keys -t "$S2S_EVAL_PANE" "'"${SIM2SIM_EVAL_CMD}"'"
  S2S_DASH_PANE=$(tmux split-window -h -t isaaclab:sim2sim.0 -P -F "#{pane_id}")
  tmux send-keys -t "$S2S_DASH_PANE" "'"${SIM2SIM_DASHBOARD_CMD}"'"
  S2S_VIEW_PANE=$(tmux split-window -v -t "$S2S_DASH_PANE" -P -F "#{pane_id}")
  tmux send-keys -t "$S2S_VIEW_PANE" "'"${SIM2SIM_VIEW_CMD}"'"
  tmux select-pane -t isaaclab:sim2sim.0
  tmux select-window -t isaaclab:list-envs
  tmux attach -t isaaclab
'
