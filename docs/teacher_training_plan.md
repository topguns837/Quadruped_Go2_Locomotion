# Teacher training — execution plan

Written 2026-12-22. Stage 1 of [teacher_student_distillation_plan.md](teacher_student_distillation_plan.md): train the privileged
**teacher** that reads the terrain heightmap directly in its actor. Trained with PPO, two-phased like Train C (phase 1 easier
terrain, phase 2 rougher), entirely through a profile. Never deployed — only its actions are distilled into the depth student later.

## Key finding: the teacher needs no new code

Train B already:
- uses `Quadruped-Locomotion-Go2-Rough` — the **camera-free** task, so the teacher trains fast (2048+ envs, ~3.4 s/iter);
- builds the `terrain` observation group (17×11 heightmap + 4 foot contacts + 4 clearances = 195) and routes it to the **critic**
  (`agent.obs_groups.critic: [critic, terrain]`);
- is two-phased with a per-phase `terrain:` file and warm-starts from iter4;
- uses the stock `ActorCritic` (MLP) policy via `PPORunnerCfg`.

The teacher is B **plus one line** that also routes the heightmap into the actor:

```yaml
agent.obs_groups.policy: [policy, terrain]
```

With that, the stock `ActorCritic` sizes its actor to 47 (proprio) + 195 (terrain) = **242** inputs automatically, and the iter4
warm start zero-pads `actor.0` from 47→242 and `critic.0` from 50→245 (the general `widen_state_dict` rule — verified, no code
change). No new agent cfg, no new gym task, no new Python. Everything is in the profile, as required.

## The profile: `src/training/profiles/rough_teacher_iter4.yaml`

Created as a scaffold (copied from `rough_b_iter4.yaml`) with the teacher changes applied and every terrain/curriculum/DR/budget
value left as a `# USER` proposal for you to set. Differences from B:

| Field | B (`rough_b_iter4`) | Teacher (`rough_teacher_iter4`) |
|---|---|---|
| `experiment_name` / `run_dir` | `go2_rough_b_iter4` | `go2_rough_teacher_iter4` / `run_rough_teacher_iter4` |
| `agent.obs_groups.policy` | *(default `[policy]`)* | **`[policy, terrain]`** — heightmap in the actor |
| `agent.obs_groups.critic` | `[critic, terrain]` | `[critic, terrain]` (unchanged) |
| everything else | — | identical (same recipe, warm start, rewards, terminations, forward-biased commands, two phases) |

Unchanged from B and deliberately so:
- **Warm start from iter4, no freeze.** `warm_start: {checkpoint: …/model_24999.pt, difficulty_scale: 0.0}` with *no*
  `freeze_actor_iterations` — the teacher must learn the terrain columns from iteration 0, so nothing is frozen. (The freeze
  machinery is only on `ActorCriticPerceptive`; the stock `ActorCritic` must not be asked to freeze.)
- **Normalization off.** Raw inputs, like iter4/A/B, so iteration 0 == iter4 and the warm start is exact.
- **Forward-biased commands** (`lin_vel_x [-0.4,1.0]`, `lin_vel_y [-0.6,0.6]`). The teacher has no camera and could be
  omnidirectional, but the student will imitate it and *does* have a forward-only camera, so the teacher must be trained on the
  same command distribution the student will face.
- **`foot_stuck` / `toppled` terminations on.** Same episode semantics, so the teacher learns to avoid them and the student
  inherits that behaviour by imitation.

Two phases, mirroring C (you set the values):
- **Phase 1 `clean`:** `terrain: rough_terrain_phase_1` (easier mix), mild forces (5 N / 1 Nm), faster difficulty step.
- **Phase 2 `realistic`:** `terrain: terrain` (full mix), full DR/forces of the baseline.

## Steps

1. **Profile scaffold** — done (`rough_teacher_iter4.yaml`). You set the `# USER` values (terrain files, phase lengths, forces,
   `up_thresh`, termination thresholds).
2. **Dry run** (no GPU): `bash src/training/train.sh --profile rough_teacher_iter4 --dry_run` — confirm the per-phase commands carry
   `agent.obs_groups.policy=[policy,terrain]`, the right `env.terrain_config` per phase, and the warm start. (Verified at scaffold
   time.)
3. **Pre-flight width check** (needs Isaac, one process): `check_profile.py --profile rough_teacher_iter4 --checkpoint
   models/11_18_26_iter4_realistic/model_24999.pt` — confirm actor 242 / critic 245 and that the warm start widens 195 columns on
   each. (`check_profile` may need a small change to sum `obs_groups.policy` when it includes `terrain`; flagged below.)
4. **Smoke run** (3 iters, 2048 envs, headless): confirm iteration 0 acts like iter4 (action-noise std ≈ iter4), the actor really is
   242 wide, and training steps without error. Delete the smoke folder.
5. **Full run:** `bash src/training/train.sh --profile rough_teacher_iter4`. ~2048 envs, two phases, your iteration budget.
6. **Stage-1 gate (critical):** `eval_terrain.py` on the final teacher vs the blind A/B baseline. The teacher must **clearly beat
   blind on gaps and steps** (much lower fall rate, higher terrain level). The whole distillation route depends on this: a policy
   with perfect perception that still cannot cross gaps means the problem is reward/curriculum/DR, not perception — fix that first.

## Things to verify / possible small fixes (not blocking the profile)

- **`check_profile.py` and `train_profile` obs-width check:** today they sum `obs_groups.policy` expecting `[policy]`. With
  `[policy, terrain]` the expected actor width is 242; confirm the check reads the override rather than the registered default. If it
  hardcodes `[policy]`, a one-line fix to read the resolved obs_groups is needed.
- **`network_probe` / viewer:** the teacher is a stock `ActorCritic` (already understood); the wider actor.0 just shows more input
  columns. The per-input usage panel will now show a `terrain` share — useful to confirm the teacher actually uses the heightmap
  (unlike the depth student, this share should climb well above 0).
- **Curriculum ramp:** the A/B runs never ramped `difficulty_scale` on Rough (`up_thresh` 0.8 vs ~0.6 time-outs). The teacher scaffold
  carries the `0.55` proposal; set it so the teacher actually sees phase-2 disturbances.

Nothing here is committed. The profile is a scaffold with `# USER` values for you to set before the real run.
