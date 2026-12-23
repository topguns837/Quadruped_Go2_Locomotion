# Teacher–student distillation for perceptive locomotion

Written 2026-12-22. Execution plan for the route decided after the depth-use diagnosis: **both Train C runs ignore the camera**
(zeroing or shuffling depth changes fall rate by < 2 robots in a 240-robot ablation; the depth columns of `actor.0` barely grew).
The diagnosis ruled the camera and encoder *in* (DeFM separates flat/gaps/steps/blocks at 92% on synthetic depth; the hazards are
in view ~0.5–1.5 m ahead) and pointed at **no optimisation pressure**: plain PPO from a blind iter4 warm start never finds a use
for depth, because a reactive blind gait already captures most of the return.

The fix, standard in the literature, is **two-stage teacher–student**:

1. **Teacher** — a privileged policy that reads the *terrain heightmap* directly in its actor. Trained with PPO. Cheap and fast
   (no camera render). Never deployed.
2. **Student** — the deployable depth + GRU + iter4-MLP network. Trained by **DAgger distillation**: the student rolls out, the
   teacher labels every visited state, the student regresses to the teacher's action (dense supervised target, not a sparse reward).
3. **Optional PPO fine-tune** of the student afterwards, to recover reward-shaped behaviour the pure-MSE student loses.

This plan does **not** change any training profile's terrain / curriculum / DR values — the user sets those. It specifies the
code, config and procedure the distillation route needs.

---

## 0. Why this works where end-to-end PPO did not (research)

- **Everyone does two stages.** Agarwal et al. (legged locomotion in the wild, CoRL 2022), Extreme Parkour, ANYmal parkour, LOAD
  (arXiv 2610.17930), Parkour-Learning (app16073448), Distillation-PPO (arXiv 2503.08299): a privileged *heightmap/scandots* teacher
  trained with RL, then a depth student trained by supervised imitation (often DAgger). Direct depth-PPO is rare and, where
  compared, far worse (one Go2 project: distilled 14.53 m vs end-to-end RL 1.57 m).
- **Why distillation and not more PPO.** The teacher gives the camera path a *dense, per-step target* ("output this action").
  PPO's reward-only signal is too weak and too noisy to move the near-zero depth columns — exactly our observed failure. The
  SiROP RSL project notes the student/teacher *information gap* usually needs this supervised step.
- **DAgger (student visits its own states).** RSL-RL's `Distillation` is already DAgger: the student `act`s in the env, the teacher
  labels the student's states. This avoids the covariate-shift of pure behaviour cloning on teacher trajectories.
- **Known distillation failure modes to respect.** LOAD found that updating the depth encoder *and* the terrain memory jointly made
  distillation diverge; they froze upstream modules and trained encoder+actor only. Distillation-PPO adds a PPO stage because pure
  MSE cannot be reward-tuned. PROOF explicitly supervises the "vision unreliable" case so the student does not blindly trust depth.
- **Frozen DeFM is a fine encoder.** DeFM (arXiv 2601.18923) reports frozen EfficientNet-B0 matching a scratch CNN on ANYmal ladder
  climbing with better noise robustness. Our own D2 probe confirms it carries the terrain signal.

**The single most important de-risking step:** train the teacher first and **prove it crosses gaps/steps with the privileged
heightmap.** If a policy with *perfect* perception still cannot solve the terrain, the problem is reward/curriculum/DR (recall the
DR `difficulty_scale` never ramped on Rough — the `up_thresh` issue), not perception, and no student can do better. The teacher is
the cheap experiment that tells us which world we are in before we spend time on the camera.

---

## 1. Architecture

### Teacher (privileged, trained first, never deployed)
```
proprio (policy, 47)  ─┐
terrain heightmap+     ─┴─→  MLP [256,512,128] ELU  ─→  12 actions      (actor)
  contacts+clearances (terrain, 195)
critic: [critic 50 | terrain 195] ─→ MLP [256,512,128] ─→ V             (value)
```
- Plain **`ActorCritic`** (RSL-RL stock, MLP, no memory). The heightmap is full and current each step, so the teacher needs no GRU
  (this matches legged_gym's MLP teacher).
- This is **Train B with the `terrain` group added to the actor as well as the critic** — the "teacher variant / `actor_privileged`"
  already foreseen in `docs/perceptive_locomotion_plan.md` §4.B. Only the `obs_groups` routing differs from B.
- Warm-started from iter4: proprio columns copied, the 195 terrain columns zero-padded (existing `apply_warm_start` widening).

### Student (deployable; identical in shape to today's `ActorCriticPerceptive` actor)
```
proprio (policy, 47) ───────────────────────────────────────────────┐
depth (depth group) → encoder → visual_proj(128) → GRU(→64) → h ─────┴─→ [47 | 64] → MLP [256,512,128] → 12 actions
  encoder = frozen DeFM features  (encoder:"features")  OR  small_cnn
```
- Reuses `ActorCriticPerceptive`'s actor exactly, so the distilled student exports/deploys through the existing path and the
  network viewer already understands it.
- GRU because the camera cannot see the ~0.45 m strip under the front feet (D3); memory must carry the last-seen ground.

---

## 2. Code changes

RSL-RL 3.1.2 already ships `Distillation`, `StudentTeacher(Recurrent)` and `DistillationRunner`, and `train.py` already branches on
`agent_cfg.class_name == "DistillationRunner"`. The gaps are: the stock `StudentTeacher*` **asserts 1-D observations** (rejects the
image), its student puts *all* inputs through one GRU (we want only depth through the GRU), and the teacher must be loadable from our
PPO checkpoint. So:

| # | Change | File | Notes |
|---|---|---|---|
| 1 | **`StudentTeacherPerceptive`** module | `agents/actor_critic_depth.py` (or new `agents/student_teacher_perceptive.py`) | New `nn.Module` implementing the StudentTeacher interface the `Distillation` alg calls: `act`, `act_inference`, `evaluate` (= **teacher** forward, not a critic), `reset(dones, hidden_states)`, `detach_hidden_states`, `get_hidden_states`, `update_normalization`, `load_state_dict`. Student = reuse `ActorCriticPerceptive`'s actor (DepthEncoder/features + visual_proj + GRU + proprio-MLP). Teacher = plain `MLP` on `[policy, terrain]`, `eval()`, `requires_grad_(False)`. `obs_groups = {"student":["policy","depth"], "teacher":["policy","terrain"]}`. Bypass the 1-D assertion for the depth group; carry the GRU hidden state step-by-step across the `Distillation.update` generator and zero it on `dones`. |
| 2 | **Register the class for `eval()`** | `agents/actor_critic_depth.py::register_with_runner` | `Distillation._construct_algorithm` does `eval(class_name)` **inside `rsl_rl.runners.distillation_runner`**, so also set `distillation_runner.StudentTeacherPerceptive = …` (today it only injects into `on_policy_runner`). |
| 3 | **Teacher load for distillation** | `train.py` | Add `--teacher_checkpoint` (fresh distill runs). Map it to the runner's teacher load; `StudentTeacher.load_state_dict(strict=False)` accepts a teacher-only PPO checkpoint (it renames keys and drops the critic). The runner already errors if `loaded_teacher` is false. Keep `--warm_start` usable to seed the *student's* proprio-MLP from the teacher's MLP (optional; speeds convergence). |
| 4 | **Agent configs** | `agents/rsl_rl_ppo_cfg.py` | (a) `PPORunnerTeacherCfg(PPORunnerCfg)`: `experiment_name="go2_rough_teacher"`, `obs_groups={"policy":["policy","terrain"],"critic":["critic","terrain"]}`, stock MLP `ActorCritic` policy. (b) `DistillationRunnerVisionCfg`: `class_name="DistillationRunner"`, `obs_groups={"student":["policy","depth"],"teacher":["policy","terrain"]}`, `algorithm=RslRlDistillationAlgorithmCfg(class_name="Distillation", loss_type="mse", gradient_length=24, num_learning_epochs=1, learning_rate=1e-3, max_grad_norm=1.0)`, `policy=…(class_name="StudentTeacherPerceptive", encoder="features"/"small_cnn", rnn_hidden_dim=64, visual_proj_dim=128)`. |
| 5 | **Profile plumbing** | `training/profile_resolve.py`, `train_profile.py`, `check_profile.py` | New top-level key `teacher_checkpoint:` (validated like `warm_start.checkpoint`) → `--teacher_checkpoint`. Let a profile select the teacher / distillation agent cfg (today the agent cfg is fixed by task registration — add an `agent_cfg:` selector or register `-Teacher` / `-Distill` task variants). Make `check_profile` sum student vs teacher obs groups separately. |
| 6 | **Gym registration** | `env/.../__init__.py` | Register `…-Go2-Rough-Teacher` (privileged actor) and `…-Go2-Rough-Distill` (student) pointing at the two new agent cfgs, or carry the agent cfg entirely through the profile. |
| 7 | **Exporter / deploy** | none expected | Student == `ActorCriticPerceptive` shape → existing JIT/ONNX export and `go2_obs_stacking`-style deploy profile apply. Confirm the exporter pulls the student sub-module, not the whole StudentTeacher. |
| 8 | **Probe / viewer** | `training/network_probe.py`, `common/network_viewer.py` | Teach them `class_name="StudentTeacherPerceptive"` (student path is the same layers as `ActorCriticPerceptive`; teacher path is read-only). |

### Tests (CPU, no sim — pattern of the existing `test_actor_critic_perceptive.py`)
- `StudentTeacherPerceptive` builds from a synthetic TensorDict with an image `depth` group; `act`/`act_inference` return `(N,12)`;
  `evaluate` runs the teacher; hidden state resets on `dones`.
- `load_state_dict` loads a saved privileged `ActorCritic` teacher checkpoint into `self.teacher` and sets `loaded_teacher`.
- One `Distillation.update` step runs and produces a finite MSE loss and a gradient on the student only (teacher frozen).
- `register_with_runner` makes the name resolvable inside `distillation_runner`.
- Profile-resolution test for the teacher and distill profiles (obs-group widths vs a checkpoint), in the healthcheck container.

---

## 3. Training procedure

### Stage 1 — Teacher (PPO, privileged heightmap in the actor)
- Fast: the `terrain` group comes from the height table, not the camera, so this runs at 2048–4096 envs like A/B (~3.4 s/iter).
- Phases/terrain/DR: the user's choice. Recommended: the same two-phase shape as the current C profiles (easy terrain + low DR,
  then full terrain + full DR), and **fix the DR curriculum `up_thresh`** so `difficulty_scale` actually ramps on Rough.
- Warm start from iter4 (`warm_start.checkpoint=models/11_18_26_iter4_realistic/model_24999.pt`, difficulty 0, short freeze).
- **Gate (critical):** on `eval_terrain.py`, the teacher must clearly beat the blind A/B baseline on **gaps and steps** (much lower
  fall rate, higher terrain level). If it does not, stop and fix reward/terrain/curriculum — do not proceed to the student.

### Stage 2 — Student (DAgger distillation)
- Load the Stage-1 teacher via `--teacher_checkpoint`. Student acts; teacher labels; MSE over BPTT windows (`gradient_length`).
- Encoder: start with **frozen DeFM features** (`encoder:"features"`, `env.depth.encoder:"defm"`); the `small_cnn` student is the
  comparison. Per LOAD, keep the encoder frozen while the GRU+MLP learn to avoid divergence; unfreeze later only if needed.
- Depth realism ramped (noise ∝ z², holes, edge dropout, latency 40–140 ms, fps, extrinsics jitter), matching deploy.
- Terrain: reuse the teacher's phase-2 terrain so the student imitates on the states that matter.
- Envs: camera-render-limited (as today). DAgger is sample-efficient, so fewer envs are acceptable here.
- **Gate:** the **zero-depth ablation** (our new `--zero_depth` flag / harness) now shows a real drop on gaps/steps, and the student
  comes within ~10–15% of the teacher's gap/step performance.

### Stage 3 — Optional PPO fine-tune
- Switch back to `PPORunnerVisionCfg` (student actor + privileged critic), warm-start from the distilled student, short PPO run to
  recover reward-shaped behaviour (gait, posture) that pure MSE does not optimise. Distillation-PPO's second stage.

---

## 4. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Teacher can't solve gaps even with the heightmap (reward/curriculum, not perception) | The Stage-1 gate catches this *before* any camera work. Fix DR ramp (`up_thresh`), gap depth, foot/stumble rewards first. |
| Recurrent-student distillation diverges (LOAD) | Freeze the encoder; train GRU+MLP only; modest `gradient_length` (24); `max_grad_norm` 1.0. |
| Hidden-state handling bugs in the custom module | Mirror `ActorCriticPerceptive` exactly; reuse the `inference_mode` reset fix from the ablation harness; CPU unit test on reset-on-dones. |
| Pure MSE loses gait/posture quality | Stage 3 PPO fine-tune. |
| Student over-trusts depth; fails on sensor dropout | Ramped depth realism in Stage 2; optionally PROOF-style supervision of the no-vision case. |
| Teacher–student action mismatch (teacher explores, student can't) | Teacher labels are *mean* actions (`evaluate`), student regresses to mean; exploration is the student's own during rollout. |

## 5. Milestones / sequence
1. Code: teacher agent cfg + gym variant; verify a 3-iter teacher smoke run trains (privileged actor, 2048 envs).
2. Teacher full run; **Stage-1 gate** on `eval_terrain.py` (gaps/steps vs blind baseline).
3. Code: `StudentTeacherPerceptive`, `register_with_runner`, `train.py --teacher_checkpoint`, distill agent cfg + profile; CPU tests.
4. Distill smoke run (3 iters, teacher loaded, finite MSE, student-only grad).
5. Student full run; **Stage-2 gate** (zero-depth ablation shows a real drop).
6. Optional Stage-3 PPO fine-tune; export; deploy profile.

Nothing here is committed. Terrain/curriculum/DR values are left for the user to set per the project convention.
