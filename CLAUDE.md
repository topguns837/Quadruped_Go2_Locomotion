# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Reinforcement learning project for training a Unitree Go2 quadruped robot in NVIDIA Isaac Lab. The core environment is `Quadruped-Locomotion-Go2`, a ManagerBasedRLEnv that tracks velocity commands (linear x/y, angular z) with extended pitch/lean angle control. Uses RSL-RL (PPO) for training.

## Key Dependencies

- Isaac Sim 5.1.0 + Isaac Lab v2.3.2
- RSL-RL 3.1.2 (PPO runner, `rsl-rl-lib`)
- Python 3.11

## Repository Structure

Everything lives under `src/`, one folder per stage. **Rule: a file lives in the stage that runs it; if two or more
stages run it, it lives in `src/common/`.** Every command is run from the repo root.

```
src/
  env/                      # WHAT the robot/task is: the Isaac Lab extension (pip install -e src/env)
    quadruped_go2_locomotion/
      __init__.py           # Gym registration (Quadruped-Locomotion-Go2, ...-Play)
      env_cfg.py            # Main env config (scene, observations, rewards, events, curriculum, terminations)
      robot_cfg.py          # Go2 + arm actuators (kp/kd), USD asset
      agents/rsl_rl_ppo_cfg.py   # PPO hyperparameters (PPORunnerVisionCfg = Train C)
      agents/actor_critic_depth.py  # Train C policy: depth CNN + GRU actor, privileged critic; register_with_runner() makes RSL-RL find it by name
                            #   + ActorCriticPerceptive (picture -> GRU only, proprio straight into the actor MLP, plain-MLP critic; select with agent.policy.class_name)
      agents/warm_start.py  # widen a trained checkpoint into a bigger network (zero columns), so a new run starts acting like iter4; profile key `warm_start:`
      modules/defm_encoder.py  # vendored frozen DeFM EfficientNet-B0 depth encoder (no pip install); weights via resources/fetch_defm.sh into .pretrained_checkpoints/
      mdp/                  # commands.py rewards.py observations.py actions.py events.py curriculums.py ... sensor_names.py foot_pose.py (read the slow PhysX body names / COM offsets once; reward terms must use them, not sensor.body_names or body_com_pose_w, which cost ~200 ms of a 250 ms step)
                            #   Rough task only: terrain_reference.py (height tables) terrain_relative.py + terrain_curriculum_math.py (torch maths) terrain_rewards.py terrain_observations.py (critic-only `terrain` group: heightmap, foot contacts/clearances; critic reads it via `agent.obs_groups.critic=[critic,terrain]`)
      terrains/             # terrain.yaml (THE terrain mix: types on/off, weights, difficulty, limits), height_fields.py (shapes, numpy only),
                            #   terrain_config.py (loader), terrain_cfg.py (Isaac Lab grid), flat.yaml; tasks ...-Go2-Rough[-Play] in rough_env_cfg.py
      resources/            # USD assets
    tools/                  # list_envs.py zero_agent.py random_agent.py compose_go2_with_arm.py preview_terrain.py (pictures of every terrain type)
    tests/
  training/                 # HOW a policy is trained
    train.sh (THE entry point: reads profiles/<name>.yaml; top-level num_phases = number of entries under phases:)
    train_profile.py train_batched.sh train.py (worker) train_mem_guard.sh cleanup_old_runs.py
    network_probe.py (opt-in, read-only: --probe_every N or a profile's `probe: {every: N}` records per-layer gradients, update ratios, per-input usage to TensorBoard Probe/* and <run>/probe/, incl. actor.onnx/critic.onnx for netron)
    network_snapshot.py (no training run needed: `--checkpoint model_N.pt` or `--profile NAME` writes a static view to logs/network_views/<name>, structure + weights only; open it with common/network_viewer.py --logdir)
    check_profile.py (pre-flight: profile -> real env cfg -> obs widths vs a checkpoint) profile_resolve.py
    profiles/               # training recipes (--profile <name>)      tests/
                            #   a profile (top level) or a phase can link a terrain file: `terrain: rough_terrain_phase_1` (a bare name = src/env/.../terrains/<name>.yaml,
                            #   else a path from the repo root); it becomes that phase's env.terrain_config. All phases must share the tile grid (rows/columns/size/resolution).
                            #   `warm_start: {checkpoint, difficulty_scale?, freeze_actor_iterations?}` starts a fresh run from a trained parent (agents/warm_start.py)
  play/                     # run/evaluate a policy in Isaac Sim: play.py eval_velocity_tracking.py verify_obs_stacking.py
                            #   eval_terrain.py (score a policy per terrain type x difficulty row on a fixed course; scoring rules in terrain_scoring.py, numpy only)
  sim2sim/                  # MuJoCo runner for exported policies (see src/sim2sim/README.md)
  deploy/                   # real-robot deployment over unitree_sdk2py (README.md, Checklist.md)
    profiles/               # per-policy recipes incl. observation stack depth (--deploy_profile <name>)
    configs/safety_profiles.yaml   # session caution levels (--safety_profile <name>)
    wireless/ tools/ tests/
  healthcheck/              # repo health check: ./healthcheck.sh runs run.py in a throwaway *_testing container (profiles/, cases.yaml, coverage)
  common/                   # shared by 2+ stages: cli_args.py live_dashboard.py network_viewer.py (reads <run>/probe/: diagram coloured by gradients, block/neuron toggle, input usage) manual_command_slider.py; depth camera: sensors/d435_front.yaml
                            #   (THE camera description), sensor_config.py, depth_math.py (+ _torch twin: D435 noise/speckle/dead areas/rate/latency), depth_fit.py, camera_feed.py + camera_viewer.py (live window)
models/                     # curated, committed policies (SUMMARY.md each)
logs/rsl_rl/<experiment>/   # training runs (gitignored); logs/hydra/ = Hydra per-launch dirs
docs/                       # design notes; docs/archive/ = historical artifacts
docker/ start.sh            # container workflow
```

Where do I change X? Rewards / observations / commands -> `src/env/quadruped_go2_locomotion/mdp/` and `env_cfg.py`;
kp/kd, actuators -> `robot_cfg.py` (defaults) or a profile's `env.scene.robot.actuators.<group>.stiffness/damping`; PPO -> `agents/rsl_rl_ppo_cfg.py`; a training run's recipe ->
`src/training/profiles/`; which policy/stack depth the robot runs -> `src/deploy/profiles/`; hardware caution ->
`src/deploy/configs/safety_profiles.yaml`; sim2sim scenarios -> `src/sim2sim/scenarios/`.

## Running Python Scripts

All Python scripts in this repo require the Isaac Sim environment. Use Isaac Lab's launcher:

```bash
# From repo root, use the isaaclab.sh -p wrapper:
../IsaacLab/isaaclab.sh -p src/<stage>/<script>.py [args...]
```

The `-p` flag tells `isaaclab.sh` to use the Isaac Sim Python interpreter (`_isaac_sim/python.sh`).

## Testing Code Snippets

To quickly test small code snippets without the full simulator, use Isaac Sim's Python binary directly. It sources its own env so no conda/uv setup is needed:

```bash
# One-liner — no alias or env setup needed:
$ISAACLAB_ROOT/_isaac_sim/python.sh -c "
import torch
import importlib.util as iu
spec = iu.spec_from_file_location(
    'math_utils',
    '$ISAACLAB_ROOT/source/isaaclab/isaaclab/utils/math.py')
math_utils = iu.module_from_spec(spec)
spec.loader.exec_module(math_utils)

q = math_utils.quat_from_euler_xyz(
    torch.tensor(0.0), torch.tensor(1.0), torch.tensor(0.0))
print(q)
"
```

Or add a shell alias to `~/.bashrc` / `~/.zshrc`:

```bash
alias isaaclab-python='$ISAACLAB_ROOT/_isaac_sim/python.sh'
```

Then use the same pattern: `isaaclab-python -c "..."`

> **Note:** `pxr` (USD) requires the Omniverse Kit runtime and cannot be imported without the full simulator (`isaaclab.sh -p` with an active sim). For pure-Python modules like `torch` and `numpy`, `_isaac_sim/python.sh -c "..."` works instantly. For `isaaclab` utilities, use `iu.spec_from_file_location` to load the module file directly — `import isaaclab.utils.math` triggers `isaaclab.__init__` which pulls in `pxr`.

## Common Commands

```bash
# Install the extension (requires Isaac Lab Python env)
../IsaacLab/isaaclab.sh -p -m pip install -e src/env

# List available environments
../IsaacLab/isaaclab.sh -p src/env/tools/list_envs.py

# Train with RSL-RL (PPO)
../IsaacLab/isaaclab.sh -p src/training/train.py --task=Quadruped-Locomotion-Go2 --headless

# Resume training
../IsaacLab/isaaclab.sh -p src/training/train.py --task=Quadruped-Locomotion-Go2 --resume --headless

# Batched training: 2000-iteration chunks, each in a fresh process so host RAM and VRAM are released between chunks.
# Run inside the container; resumes from the latest checkpoint and writes to ONE folder (train.py --run_dir).
BATCH=2000 TARGET=18000 EXTRA="--headless --num_envs 2048" bash src/training/train_batched.sh

# Play the latest committed model (models/); `--checkpoint logs` plays the newest local run instead
# (also --load_run / --experiment_name, or a file or folder path). Rules: src/common/model_paths.py
# --deploy_profile <name> plays the model that deploy profile points at. Play / eval rebuild the observation layout,
# history, command width, kp/kd and action scale from the model's params/env.yaml (src/play/policy_interface.py), so
# older layouts load unchanged. A new observation term or function used in training must be added to its _TERMS table.
../IsaacLab/isaaclab.sh -p src/play/play.py --task=Quadruped-Locomotion-Go2-Play --num_envs 1

# Watch the depth camera (and RGB with env.depth.backend=rtx) of any robot live, picked from a dropdown in the window.
# Works in play and train.py; headless runs publish to --camera_feed_dir, open src/common/camera_viewer.py where there is a display
../IsaacLab/isaaclab.sh -p src/play/play.py --task=Quadruped-Locomotion-Go2-Rough-Vision-Play --num_envs 4 --camera_feed env.depth.backend=rtx

# Validate environment wiring (zero action)
../IsaacLab/isaaclab.sh -p src/env/tools/zero_agent.py --task=Quadruped-Locomotion-Go2

# Validate environment wiring (random action)
../IsaacLab/isaaclab.sh -p src/env/tools/random_agent.py --task=Quadruped-Locomotion-Go2

# Sim2sim: run an exported policy in MuJoCo (no Kit needed; fetch the model once first)
./src/sim2sim/fetch_go2_model.sh
../IsaacLab/_isaac_sim/python.sh src/sim2sim/sim2sim_mujoco.py --headless --scenario src/sim2sim/scenarios/basic.yaml
```

## Training Configuration

- **Environment**: `QuadrupedLocomotionEnvCfg` (1024 envs, 40s episodes, decimation=4, dt=0.005s)
- **Robot**: Unitree GO2WITHARM (from `isaaclab_assets`)
- **Terrain**: 8x8m generator with flat (20%) + random_rough (20%), 9x21 grid
- **A training profile IS the configuration (2026-12-02).** The code defaults are the obs-stacking setup (6 frames, kp50/kd1.0, 6 command columns), and a profile states what it trains through Hydra overrides that the code resolves when training starts: `env.observations.{policy,critic}.history_length` (set on both), `env.observations.{policy,critic}.velocity_commands.params.command_dim` (5 = no height column, 6 = with; `mdp/obs_math.py`), `env.scene.robot.actuators.{hip_thigh,calves}.{stiffness,damping}` (set on both groups), `env.observations.policy.joint_vel.params.{noise_amp,cutoff_hz}` (`cutoff_hz: 0.0` = no EMA) and `env.commands.base_velocity.ranges.height: [0.337, 0.337]` to pin the height command. `iter4_realistic.yaml` therefore really is the 47-input, kp40/kd0.8 policy (history 1, `command_dim` 5, pinned height, raw joint_vel with noise 1.5), and `obs_stacking_with_height*.yaml` state their 288-input, kp50/kd1.0 setup explicitly. Only deploy-safety values stay fixed (actuator limits/armature, PhysX speed limit, flat obs layout). Guards: `src/training/tests/test_profile_isaac.py` (`RUN_ISAAC_TESTS=1`, in the health-check testing container, case `profile-isaac-resolution`) applies every shipped profile through real Hydra, compares it with the recorded `models/*/params/env.yaml` (explicit, value-checked `KNOWN_DIFFS`) and checks the built obs widths against the checkpoint; `src/training/check_profile.py --profile NAME --checkpoint model_N.pt` is the same width check as a pre-flight before a resume. `run_sim2sim_eval.sh --profile NAME` forwards a profile's architecture overrides to `play.py`; `train_profile.py --print_overrides [--arch_only]` prints them.
- **Observations**: base_ang_vel, projected_gravity, velocity_commands, joint_pos, joint_vel, last_action (actor, with additive uniform noise; base_lin_vel is critic-only). **Observation stacking (obs_stacking_with_height, 2026-11-15)**: both the policy and critic groups set `history_length=HISTORY_LENGTH` (=6) + `flatten_history_dim=True`, so with the 6-dim command (height re-added, below) the actor input is 48*6=288 and the critic 51*6=306. Isaac Lab pushes group history down to each term, so the flat layout is **term-major** ([ang_vel×6, gravity×6, command×6, joint_pos×6, joint_vel×6, last_action×6], newest sample last); `src/deploy/deploy_real.py`'s `ObsHistory` reproduces this (flags `OBS_HISTORY_TERM_MAJOR`/`OBS_HISTORY_NEWEST_LAST`), and `DeployConfig.history_length` / sim2sim `--history_length` must match the policy (**deploy defaults to `history_length: 1`, so the current single-frame kp40 policy is unaffected**; the new policy uses `src/deploy/profiles/go2_obs_stacking.yaml`). **Changing HISTORY_LENGTH changes the input dim, so a stacked policy cannot resume a single-frame checkpoint — it trains from scratch.** Before any hardware deploy, run `src/play/verify_obs_stacking.py` in the container to confirm the layout flags against the real env. **joint_vel noise + filter (obs_stacking_with_height):** the `joint_vel` obs term is `mdp.JointVelFiltered` — hardware-realistic uniform noise `noise_amp` (0.3 rad/s; the real floor measured ~0.06, the old 1.5 was adversarial and trained the ~25 Hz buzz in) added BEFORE a first-order EMA low-pass (`cutoff_hz`, 10 Hz in the obs_stacking profile), the same order deploy uses (`DeployConfig.joint_vel_filter_hz` + `ObsEmaFilter`, `mdp/obs_filters.py`), so the policy sees the same filtered joint_vel in sim and on hardware. Noise is internal to the term (`noise=None` on the ObsTerm); PLAY zeroes `noise_amp`.
- **Commands** (6-dim: lin_x, lin_y, ang_z, pitch, lean, height): lin_vel_x [-1,1], lin_vel_y [-1,1], ang_vel_z [-1,1], heading [-pi,pi], pitch (`ang_pos_y`) [-0.6,0.6], lean (`ang_pos_x`) [-0.3,0.3], height [0.28,0.38]m. **Height re-added as a command (obs_stacking_with_height):** it is a *command and a reward target only* — the policy observes the COMMANDED height (known on the robot) and is rewarded against the simulator's ground-truth base height (`root_pos_w[:,2]`), but actual height is **never** an observation (no reliable hardware height sensor), so it stays deployable and open-loop. Height is NOT zeroed for standing envs (a standing robot still holds a stance height); the hard stand-still gate (`rewards._any_commanded`) reads only command columns 0-4, so a non-zero height can't un-gate it. See `mdp/commands.py` and `mdp/height_command.py`.
- **Actions**: joint position control (scale=0.25, default offset), no clipping. Each applied target lags the policy output by 0-2 control steps (random per env per episode, `mdp/actions.py` `DelayedJointPositionAction`); `last_action` stays the policy's own undelayed output
- **Real-hardware parity (2026-10-13)**: PhysX's hard joint-speed clamp is DISABLED (`PHYSX_JOINT_SPEED_LIMIT=500` in `robot_cfg.py`; before this every policy was trained with a hidden clamp of 30.1 rad/s hip/thigh and 15.7 calf that the real robot and MuJoCo do not have, so **all policies trained before 2026-10-13 are not valid for hardware**). Nominal joint armature 0.01 (`JOINT_ARMATURE`, an assumption until measured) plus startup randomisation in `EventCfg`: friction static 0.5-1.2 / dynamic 0.4-1.0, base mass -1..+2 kg, PD gains x0.9-1.1, armature x0.5-2.0, joint friction 0-0.1 Nm, pushes +/-0.5 m/s every 8-15 s. iter4 realistic (2026-11-08): disturbance magnitudes reduced to realistic sim-to-real levels (external force +-40->+-15 N, torque +-5->+-2 Nm, base mass +-5->+-2 kg, COM/armature tightened), difficulty step 0.05->0.025 (slower ramp), and posture weights raised (height_penalty -15, stand_still 5.0, fall penalty -750); push and action delay scale with the difficulty curriculum. `QuadrupedLocomotionEnvCfg_PLAY` turns all of that off (nominal physics, no delay) so play and sim2sim compare like for like. No safety layer is in training by design; any robot-side capping is added in deploy, not here. **obs_stacking_with_height (2026-11): kp/kd raised 40/0.8 -> 50/1.0** (matches the Glowing-Torch reference stand gain; the higher kd damps the buzz), and the actuator-gain DR band widened x0.9-1.1 -> x0.8-1.2 so a kd~1.0 deploy is in-distribution. Deploy gains must match the policy in use — the current kp40 policy keeps `src/deploy/profiles/go2_locomotion.yaml` (kp40), the new kp50 policy uses `go2_obs_stacking.yaml` (kp50/kd1.0).
- **Rewards**: track_lin_vel_xy_exp(10.0), track_ang_vel_z_exp(2.0), track_pitch_exp(3.0, std 0.2), track_lean_exp(3.0, std 0.141), lin_vel_z_l2(-2.0), ang_vel_xy_l2(-0.05), dof_torques_l2(-1e-5), dof_acc_l2(-2.5e-7), action_rate_l2(-0.01), undesired_contacts(-1.0), undesired_contacts_arm(-1.0), height_penalty(-15.0 from iter4 realistic, L1 abs-error, target_height=0.337), hip_crossing(-0.5), foot_sliding(-1.0, on contact-point velocity), foot_lift(0.1), gait_coordination(1.0, dense trot shaping, scaled by command magnitude), stand_still(5.0 from iter4 realistic, zero velocity + four feet planted in default pose, gated to a fully zero command), dof_pos_limits(-1.0), joint_deviation(-0.005). `docs/archive/round3_weights_and_height.patch` no longer applies (its height hunks conflict with the height-command removal); kept as a historical artifact only
- **Terminations**: time_out (40s), body_contact (base touch >1.0N), terrain_out_of_bounds (a truncation; the terrain border is 70m so it should never fire)
- **Standing envs**: rel_standing_envs=0.12 (zero command on every component)
- **PPO**: 10000 max iterations, 24 steps/env, lr=1e-3, gamma=0.99, hidden=[256,512,128], elu, checkpoint every 100 iterations

## Architecture

### Environment Config (`env_cfg.py`)
- `QuadrupedLocomotionSceneCfg` — scene entities (terrain, robot, contact sensors, sky light)
- `QuadrupedLocomotionEnvCfg` — main training config, inherits `ManagerBasedRLEnvCfg`, sets scene/observations/actions/commands/rewards/terminations/events/curriculum
- `QuadrupedLocomotionEnvCfg_PLAY` — play config: 50 envs, no observation corruption, closer viewer

### MDP Module (`mdp/`)
- `commands.py` — `UniformVelocityCommandCfgWithPitch` extends isaac-lab's `UniformVelocityCommand` to include pitch/lean angle components (command buffer shape: [N, 6])
- `rewards.py` — custom Isaac Lab MDP reward terms for pitch tracking, lean tracking, adaptive height penalty (accounts for pitch/lean COM shift), and hip-crossing penalty
- `observations.py` — depth observation term (sampled from tiled camera output)
- `curriculums.py` — terrain level progression based on commanded vs. actual distance

### Agent Config (`agents/rsl_rl_ppo_cfg.py`)
- PPO actor-critic network configs and algorithm hyperparameters
- All standard RSL-RL settings (clip, entropy, learning rate schedule, etc.)

### Gym Registration (`src/env/quadruped_go2_locomotion/__init__.py`)
- Registers `Quadruped-Locomotion-Go2` (training) and `Quadruped-Locomotion-Go2-Play` (playback) via `gym.register()`
- Both point to `ManagerBasedRLEnv` as the entry point

## Code Style

- Line length: 120 (ruff)
- Python target: 3.10+
- Ruff config: ruff linter (E, W, F, I, UP, C92, SIM, RET) + pyright type checking
- Pre-commit (`.pre-commit-config.yaml`) is installed per clone: `pip install pre-commit && pre-commit install`
  (here: `~/.venvs/pre-commit`). It runs on staged files at every `git commit`; run it on everything with
  `pre-commit run --all-files`. It enforces: ruff **lint** with safe auto-fixes (no auto-format; `E501`, `I001`,
  `SIM105`, `SIM115`, `UP031`, `UP041`, `C901` are ignored as known debt, see `pyproject.toml`), trailing whitespace /
  final newline, valid YAML/TOML, no merge-conflict markers, no `pdb`/`breakpoint()`, no private keys, files over
  8 MB rejected (USD assets are exempt), codespell, and **no secrets** (`hostapd.conf`, `relay.key`, `*.secret`,
  `wpa_passphrase=` are refused even if force-added). `models/*/params/` dumps, `logs/` and the fetched MuJoCo
  model are never touched. Don't bypass with `--no-verify`.
- Import order: future -> standard-library -> third-party -> omniverse-extensions -> isaaclab -> isaaclab-contrib -> isaaclab-rl -> isaaclab-tasks -> first-party -> local-folder
- Google-style docstrings
- New Python files carry the BSD-3-Clause Isaac Lab license header (copy it from any `src/` file; not enforced by a hook)

## Working with Rewards

Reward terms in `mdp/rewards.py` follow the Isaac Lab MDP pattern: `def reward_term(env: ManagerBasedRLEnv, ...) -> torch.Tensor`. Each returns a tensor of shape `(num_envs,)`. To add or modify rewards, register the term in `RewardsCfg` within `env_cfg.py`.

## Working with Commands

The pitch/lean command extension in `mdp/commands.py` adds components [3] (pitch) and [4] (lean) to the base command buffer (5-dim total). There is no height component: see that file's module docstring for why, and `mdp/rewards.py`'s `base_height_l1_pitch` for how height is regulated instead (a fixed `target_height`, not a command). The robot should lean forward/backward while walking toward the sampled pitch angle. When modifying commands, ensure observation terms (e.g., `velocity_commands`) correctly feed the command values to the policy.

## Training Artifacts

- Checkpoints saved to `logs/rsl_rl/<experiment_name>/<timestamp>/model_<N>.pt`
- Exported policy (JIT + ONNX) in `logs/rsl_rl/<experiment_name>/<timestamp>/exported/policy.pt`
- Config dumps in `logs/rsl_rl/<experiment_name>/<timestamp>/params/env.yaml` and `params/agent.yaml`
- `curriculum_<N>.pt` next to every `model_<N>.pt` (written by `train.py`): the domain-randomisation `difficulty_scale` and the per-env terrain levels. They live in the env process, not in the RSL-RL checkpoint, so restoring them on `--resume` is what keeps a restarted process (batched training) from silently restarting the curriculum at difficulty 0. A checkpoint without one (older runs) prints a warning and the curriculum restarts
- Batched runs (`src/training/train_batched.sh`): RSL-RL names a batch's last checkpoint `model_{end-1}` (`model_1999`, `model_3999`, ...) and a resume restarts at the loaded checkpoint's number, so one iteration repeats per batch. The adaptive learning rate and the logged episode-reward buffers also restart each batch (a short transient in `Train/mean_reward` right after each seam, not a regression)

## Git updates

- Git adds / commits and pushes are only to be implemented after any code changes are tested and confirmed
- Do not add Claude's name to commits (no `Co-Authored-By` trailer or similar) unless the user asks for it
