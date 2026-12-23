# src/play: run and evaluate a policy in Isaac Sim

| File | Purpose |
|---|---|
| `play.py` | Play a checkpoint (`--manual_commands` slider, `--live_plot`, `--trace_out`/`--scenario` for traces, `--deploy_profile` to pick the model a profile points at, `--terrain`/`--terrain_row`/`--list_terrains` to choose the terrain type on the Rough tasks, `--show_heightmap`/`--no_heightmap`, `--zero_depth`/`--shuffle_depth`). Plays depth policies too. Also exports `exported/policy.{pt,onnx}` (not for depth policies yet). |
| `policy_interface.py` | Reads the model's `params/env.yaml` and matches the environment to it before it is created: observation terms and order, stacked frames, command width, joint-velocity filter, kp/kd, action scale. Used by play and eval. |
| `eval_velocity_tracking.py` | Isaac-vs-MuJoCo velocity/pitch/lean tracking comparison for one checkpoint (both simulators use the model's saved settings; `--mujoco_config` overrides the MuJoCo side). `src/sim2sim/run_sim2sim_eval.sh` compares seeded random command schedules instead. |
| `terrain_play.py` | Which grid columns `--terrain NAME` means and which tiles N robots get (pure Python, tested in `tests/test_terrain_play.py`); also places the robots. Shared by `play.py` and `eval_terrain.py`. |
| `verify_obs_stacking.py` | Confirms the deploy-side observation-stack layout flags against the real env (gate before hardware): runs the env once with history 1 and once stacked, each in its own process, and checks `deploy_real.ObsHistory` reproduces the env's vector. Prints PASS/FAIL. |

```bash
isaaclab -p src/play/play.py --task=Quadruped-Locomotion-Go2-Play --num_envs 1 --checkpoint models/<run>/model_<N>.pt
```

Which checkpoint loads, and which models can be played, is in the [root README](../../README.md#3-play-and-evaluate-a-policy-in-isaac-sim).
A committed `models/` checkpoint is never written into: its outputs go to `logs/play/<name>/`.
