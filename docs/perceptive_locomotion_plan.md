# Execution plan: depth-enabled locomotion alongside the blind policy

## Context
What we are building: depth + GRU in front of the iter4 policy, flat to rough terrain with hills, slopes and 1-4 low steps (no long staircases). Parts 1-4 are the decisions
and the order of work; Part 5 holds the design detail (rewards, network, tests). Your review asked for three things to be settled **before** any terrain or training work:
1. how blind and depth locomotion are configured and managed side by side, through config files and CLI args;
2. the correct camera transform, including what went wrong with positioning in October;
3. how to model a RealSense correctly in Isaac.

These are Parts 1-3 and become the first three implementation steps, after Plan 0 clears the pending work. Part 4 lists all steps.

**Your answers:** the arm stays on the robot, the camera moves forward of it, and it is tilted clearly down (15-35°).

---

## Plan 0. Pending changes, then the new branch

`development` has 19 modified and 12 new files that are not committed, all from the iter5 and profile work. `origin/development` has
also **moved on GitHub** (`b13fe5f` → `57485ae`) since our last fetch. I have not seen what those commits change.

0. **First action: write this plan into the repo** as `docs/perceptive_locomotion_plan.md`, the single document for this feature.
1. **Check nothing is training** in this checkout, then run the host tests and pre-commit on the pending changes as they are.
2. **Commit in five groups**, in this order:

| # | Commit | Main files |
|---|---|---|
| 1 | Fix the `--manual_commands` crash with 5-column commands | `mdp/commands.py`, `mdp/height_command.py`, their test |
| 2 | Add gated foot-lift and swing-clearance rewards | `mdp/gait_math.py`, `mdp/rewards.py`, reward part of `env_cfg.py`, `test_gait_rewards.py` |
| 3 | Make training profiles real configuration; add iter5 | `train_profile.py`, `check_profile.py`, `profile_resolve.py`, `mdp/obs_*.py`, all profiles, their tests, `cases.yaml`, `CLAUDE.md` |
| 4 | Sim2sim: `--profile`, `--dry_run`, foot-clearance tool | `run_sim2sim_eval.sh`, `foot_clearance.py`, their tests |
| 5 | Perception plan and design | `docs/perceptive_locomotion_plan.md` |

   iter5 goes with group 3 because that group's tests load its profile. `env_cfg.py` and `mdp/__init__.py` are split between groups 2 and 3.
3. **Fetch and read the new remote commits**, then rebase our unpushed commits onto them. If a conflict changes behaviour rather than
   just text, I stop and show you.
4. **Re-test the combined result**: host tests, pre-commit, and the full `./healthcheck.sh` in its own testing container.
5. **Push `development`** (a normal push, never forced), only if step 4 is green.
6. **Create `perceptive_locomotion`** from it. All work below happens there.

**Approving this plan approves the push in step 5.** `main` is not touched.

---

## Part 1. Managing blind and depth side by side

**Rule: a run is blind unless its profile has a `perception:` block.** Blind tasks, profiles and checkpoints stay as they are.
**The same rule holds in every stage**, not only training.

### The rule in every stage
| Stage | Same command for blind and depth | What a depth profile changes |
|---|---|---|
| Training | `train.sh --profile <name>` | Task, camera, network |
| Play | `play.py --profile <name>` (new flag) | Same, plus the camera model, pose marker and live depth window |
| Isaac evaluation | `eval_terrain.py --profile <name>` (new) | Same course and metrics for both, so results compare directly |
| Sim2sim, MuJoCo only | `sim2sim_mujoco.py --config <deploy profile>` | MuJoCo renders depth with the same sensor file, noise and latency, and the GRU state is carried |
| Sim2sim, Isaac vs MuJoCo | `run_sim2sim_eval.sh --profile <name>` | Picks the right Play task (today it is hardcoded to the blind one) |
| Deploy | `--deploy_profile <name>` | Opens the RealSense; names the blind fallback policy |
| Unit tests | `pytest` per stage | Depth tests sit beside the blind ones in each stage's `tests/` |
| Health check | `./healthcheck.sh` | Dry-run, env, train, play, sim2sim and deploy cases run once blind and once depth |

- **Rough ground in MuJoCo:** sim2sim only has a flat floor today. It gets a `--terrain` option that loads a height field exported from
  the Isaac terrain, so both simulators walk on the same ground.
- **One depth code path:** near/far limits, resizing, noise and latency live in one module in `src/common/`, used by Isaac, MuJoCo and
  the robot. Only the source of the raw image differs. On the robot, synthetic noise and latency are off.

### Where each setting lives
| What | File | Selected with |
|---|---|---|
| Camera: mount, lens, stream, noise, latency | **new** `src/common/sensors/d435_front.yaml` | `sensor: d435_front` in a profile |
| Training recipe: terrain, rewards, network, phases | `src/training/profiles/<name>.yaml` | `train.sh --profile <name>` |
| Robot recipe: policy, gains, sensor, fallback | `src/deploy/profiles/<name>.yaml` | `--deploy_profile <name>`, or `--config` in sim2sim |
| Hardware caution | `safety_profiles.yaml` (unchanged) | `--safety_profile <name>` |

The sensor file sits in `src/common/` because training, play, sim2sim and deploy all read it. The camera pose is therefore written
**once**.

### What a depth profile looks like
```yaml
task: Quadruped-Locomotion-Go2-Rough-Vision
warm_start: {checkpoint: models/11_18_26_iter4_realistic/model_24999.pt, difficulty_scale: 1.0}
perception:
  sensor: d435_front          # src/common/sensors/d435_front.yaml
  backend: raycast            # raycast | rtx            (Part 3)
  encoder: small_cnn          # small_cnn | defm_resnet18 | defm_effnet_b0
  memory: gru                 # gru | none
overrides: {...}              # Hydra paths, exactly as today
phases: [...]
```
- `train_profile.py` expands `perception:` into ordinary Hydra overrides (`env.depth.*`, `agent.policy.*`), so `--dry_run` and
  `--print_overrides` show everything and the run folder records it.
- **Precedence:** code default < sensor file < profile < phase < CLI.
- **CLI:** new `--sensor` and `--depth_backend`. Anything else already works as a trailing override, for example
  `train.sh --profile rough_c_vision env.depth.mount.pitch_deg=30`.

### Tasks and code
| Task | Adds | Used for |
|---|---|---|
| `Quadruped-Locomotion-Go2` (unchanged) | - | iter4, iter5, obs stacking |
| `...-Rough` | terrain, terrain-relative rewards, optional critic heightmap | phases A, B |
| `...-Rough-Vision` | depth camera and depth network | phase C |

Each is a subclass of the one above, in its own file (`rough_env_cfg.py`, `vision_env_cfg.py`), each with a `-Play` variant.

**One technical trap:** the config's `__post_init__` runs *before* profile overrides, so a camera pose computed there would ignore the
profile. A single `finalize_cfg(env_cfg)` runs after Hydra in `train.py`, `play.py` and `profile_resolve.py`.

### Traceability
- **Export manifest:** every export writes `policy_manifest.yaml` next to `policy.pt`: blind or depth, input shapes, the full sensor
  settings, the parent checkpoint and the git commit. Sim2sim and deploy refuse a policy whose manifest disagrees with the
  sensor file, so editing the camera file later cannot silently break an old policy. Older blind exports without a manifest still load.
- **Guards:** `_check_architecture_is_constant` and `check_profile.py` also cover the encoder, memory and image size.
- **Git:** one branch, `perceptive_locomotion`, off `development`. Useful parts of `feature/stairs` are ported with tests, never merged.

---

## Part 2. The camera transform

### What went wrong in October
| Symptom | Finding | Fix |
|---|---|---|
| Camera pose looked frozen while the robot turned | Most likely a **misread diagnostic**. Isaac Lab's `camera.data.quat_w_world` holds the **startup** pose unless `update_latest_camera_pose=True`, which was never set. Both my October tests and the marker in `play.py` read that field | Set the flag in Play; test the depth image, not the reported pose |
| Mesh and sensor never lined up | **Our RealSense USD has a tilt built in** (see below), so no 90° correction could align it | Replace the asset; use the `world` convention (+X forward, +Z up) for the sensor, which needs no hand-written quaternion |
| Arm filled the image | The arm's base occupies the usual camera spot (below) | Mount forward of it |
| Edits had no effect | `play.py` had to be restarted; config is read once | Mount becomes a profile/CLI value, printed at startup |

I told you then that Isaac had a tracking bug. I no longer think so, and step 2 settles it with a turning robot.

### What the sources say
| Source | Lens position from `base` (m) | Tilt down |
|---|---|---|
| `go2_ros2_sdk` URDF (your link) | 0.2203, 0, 0.1225 | 2.9° |
| `ZiwenZhuang/parkour` Go2 depth config | 0.24, -0.0175, 0.12 (±1-3 cm) | 21-25° |
| Our October placeholder | 0.285, 0, 0.11 | 30° |

- Our robot USD has `Head_upper` at (0.285, 0, 0.01) with no rotation, identical to the URDF, so the frames agree.
- The two sources agree on position within 2 cm, but both assume **no arm**. The URDF's mount is a plain placeholder cylinder, not a
  real bracket.
- **In our model the URDF position is inside the arm's base link**, which covers x 0.196-0.242, z 0.089-0.129.

### Proposed starting pose: x 0.29, y 0.0175, z 0.1225, tilt 23°
I checked D435-sized housings (90 × 25 × 25 mm) against the arm and head meshes, at 23° tilt:

| x (m) | Gap to arm | Arm in view |
|---|---|---|
| 0.2203 (URDF) | none, overlaps | 41% |
| 0.27 | 3 mm | 0% |
| 0.28 | 12 mm | 0% |
| **0.29** | **22 mm** | **0%** |
| 0.30 | 32 mm | 0% |

- 0.29 is **7 cm forward of the URDF**, the smallest round value with about 2 cm for a bracket and cable. Neither arm nor head is in
  view from 15° to 30° tilt.
- `y = 0.0175` because the D435's depth origin is its **left** imager, 17.5 mm from the housing centre (`realsense2_description`).
- At 23° the first visible floor is 0.37 m ahead of the lens, against 0.74 m at the URDF's 2.9°. About two thirds of the image is
  floor within 2 m, instead of one third. The ground under the feet is still never visible, so the GRU is still needed.

This is a starting value. The bracket decides the real one, and calibration measures it: the floor-plane fit gives height, pitch and
roll; x and y come from a tape measure. Randomisation of ±1 cm / ±2° covers the rest.

### A realistic camera model that lines up with the sensor
I inspected the `realsense_d435.usd` we have. It is a detailed mesh, but not usable as it is:

| Property | In our file | Needed |
|---|---|---|
| Built-in rotation | 90° turn **plus about 20° of tilt** | None: +X is the viewing direction, +Z up |
| Up axis and units | Y-up, millimetre values labelled as centimetres | Z-up, metres |
| Origin | Neither the housing centre nor the lens | The depth origin (left imager) |
| Colour | No material, so plain grey | Aluminium body, dark glass front |

- **New asset:** `resources/realsense_d435/d435.usd`, converted by a small script from the official D435 mesh in Intel's
  `realsense2_description`. Its offset from the lens is documented, so nothing is aligned by eye. If that mesh or its licence does not
  suit, I correct our current file instead.
- **One pose drives both:** the sensor and the model read the same mount values, so they cannot drift apart.
- **Where you see it:** in `play.py` by default, next to the pose marker. Training leaves it out, since it has no effect on physics or
  ray-cast depth. MuJoCo shows a simple box of the same size at the same pose.
- **Alignment tests:**
  - the front glass faces along the camera axis within 0.5°, and the left lens sits within 2 mm of the depth origin;
  - both still hold while the robot turns and pitches;
  - the `rtx` depth image is the same with and without the model, so the camera never sees its own housing.

---

### Watching the camera live
`--camera_feed` (play and training) publishes one robot's depth, and RGB on the `rtx` backend, to a folder, and opens a window
(`src/common/camera_viewer.py`, system Python and tkinter) with a dropdown listing every robot. Picking one in the dropdown switches
the feed while the sim runs. Only the picked robot's image is written, so the cost does not grow with `--num_envs`.

```bash
# play: RGB needs the rtx backend (a Hydra override); on raycast the RGB panel says why it is empty
isaaclab.sh -p src/play/play.py --task=Quadruped-Locomotion-Go2-Rough-Vision-Play --num_envs 4 \
    --camera_feed --camera_env 0 env.depth.backend=rtx
# a headless run (training, or a container without a display) publishes too; open the window where there is a display
/usr/bin/python3 src/common/camera_viewer.py --camera_feed_dir /tmp/camera_feed
```
Flags: `--camera_feed`, `--camera_env N` (first robot shown), `--camera_feed_hz` (default 50 = every sim step, the most there is), `--camera_feed_dir`,
`--camera_feed_raw`. MuJoCo sim2sim will write the same folder format when it gets depth (step 3b), so the same window will show it.

The depth panel is drawn in RealSense Viewer's own **Jet** map (blue near, cyan, yellow, red, dark red far) over the fixed sensor range
`near..far`, so the same colour means the same distance in both windows. By default the image shown has been through the D435 sensor
model of Part 3 (noise, quantization, holes), so you can hold it next to RealSense Viewer; `--camera_feed_raw` shows the clean render
instead. It is a separate noise sample from the policy's, and has no frame-rate or latency (not visible in a still view).

## Part 3. Modelling the RealSense in Isaac

**Step 3a (Isaac) is built; 3b (MuJoCo depth) is a later step.** The depth the policy sees is the camera's clean render passed
through one parametric sensor model, `src/common/depth_math.py` (numpy: fit tool, MuJoCo, robot) and its GPU twin
`src/common/depth_math_torch.py` (training and the live window), with parameters in `src/common/sensors/d435_front.yaml`. The
model is **fitted to a real recording** from this camera, not tuned to the datasheet.

### What the real camera gave us (recording `20261217_140554.db3`, an indoor hall)
| Measured | Value |
|---|---|
| Camera, firmware, link | D435F, firmware 5.17.0.10, USB 2.1 |
| Mode | **480×270 at 59.5 Hz** (848×480 is only offered at 6-10 Hz on this link; 640×480 at 30 Hz) |
| Intrinsics (factory) | fx = fy = 240.12, cx = 242.70, cy = 136.41, no distortion; **90.0° × 58.7°** field of view |
| Baseline | 49.97 mm; depth unit 1 mm; laser 150 mW, emitter on |
| **Sub-pixel step** | disparity is quantized to **1/32 pixel** (the lattice shows in 98% of far pixels) |
| Holes | 16-35% of pixels invalid in the hall; mean run 5 pixels wide at 106×60 |

The earlier 848×480, 87° values in this plan were nominal D435 numbers; the table is what this unit does.

### The model, in order (on the clean `distance_to_image_plane` image; no reading is always `0.0`)
| Step | What it does | Parameter (`noise:` in the sensor file) |
|---|---|---|
| 1. Range | Pixels outside `near..far` (0.28-2.0 m) have no reading | `range` |
| 2. Depth noise | In disparity: `d = fx·B/z`, add Gaussian noise, quantize to 1/32 px, convert back. A constant disparity error gives `σ_z = s·z²/(fx·B)` and the stair-stepping of far depth. The noise is blotchy, not grainy: blurred over `noise_corr_px` pixels and rescaled so its spread is unchanged | `disparity_px`, `noise_corr_px`, `subpixel_steps`, `baseline_m` |
| 3. Holes | The occlusion shadow of a near surface (far pixels just left of its left edge), the left strip the right imager cannot see, random **single-pixel** dropout that rises with distance, and in some episodes **large dead areas** (a few smooth-edged regions, mostly at the image border, kept for seconds then moved) | `shadow_max_width_px`, `occlusion_margin_px`, `dropout_1m`, `dropout_exp`, `dropout_scale`, `dead_patch_prob`, `dead_patch_coverage`, `dead_patch_hold_s` (Step 3a.2) |
| 4. Range again | Noise can push a pixel just outside the range | |
| 5. Rate and delay (`DepthStream`) | The sensor only captures every `1/fps` s and the frame reaches the policy 40-140 ms later (a per-env number of steps drawn at each reset). 60 Hz against a 50 Hz control loop is a new frame every step; a 25 Hz sensor repeats each frame twice | `timing.fps`, `timing.latency_ms` |

- **Noise is at the sensor's resolution:** steps 2-3 use the sensor's own focal length (240 px), not the one scaled to 106×60.
- **Training adds it, Play does not:** `env.depth.add_noise` is on in training and off in `_PLAY` (and eval, sim2sim), so play compares
  clean depth like for like. On the robot only the range cut and resize run: the real sensor supplies the noise.
- **Where it lives:** `mdp.DepthImage` (`mdp/depth_sensor.py`) reads `scene["depth_camera"]`, applies steps 1-5 and resets with the
  episode. It is not wired into the policy's observations yet (step 8). The old `observations.depth_array` (wrong annotator) is gone.
- **Still provisional:** `disparity_px` (0.08, datasheet-consistent; the recordings imply 0.05-0.13) until a held-still wall clip exists. The hole numbers were fitted in Step 3a.2; `subpixel_steps: 32` and the intrinsics are measured.

### Fitting to your camera
`src/deploy/tools/extract_realsense_bag.py` reads a RealSense Viewer recording (`.db3`, read-only) into depth frames and intrinsics;
`src/deploy/tools/fit_depth_noise.py` fits the `noise:` block and prints the measured error against distance next to the model's.
What each part of the fit needs:

| To fit | Record |
|---|---|
| `disparity_px` (error vs distance) | The camera **held still** facing a flat wall, a few seconds each at about 0.5, 1, 1.5 and 2 m (`--static`) |
| `dropout_*`, `noise_corr_px`, `occlusion_margin_px` | The floor as the robot will see it: camera at **about 0.46 m height, tilted 23° down**, 50+ frames; `fit_depth_noise.py --floor CLIP[:START:STOP]` |
| `shadow_max_width_px` | Geometry (`fx·B/near`), checked on objects with clear edges (boxes, a chair) in front of a wall |

On the hall clip the first fit gave a disparity error near 0.17 px, but the measured error at under 1.1 m is lower than the z² law
predicts and above it at over 3.7 m, so a single `disparity_px` fits only roughly; static-wall clips decide it.

### What the policy's image looks like
| Real D435 property | How it is modelled |
|---|---|
| Depth is measured along the optical axis | `distance_to_image_plane`, never `distance_to_camera` |
| Origin is the left imager | The mount pose *is* the depth frame; the housing is placed relative to it |
| Lens (90° × 58.7°) | A 3×3 intrinsic matrix scaled to 106×60, from the factory values above |
| Too close = no reading | Near limit applied in our depth code. The render near plane stays at 0.01 m: Isaac Lab warns that a larger one shifts the camera forward, and the stairs config used 0.28 |
| Error grows with distance² | Step 2 |
| Holes, edge dropouts | Step 3 |
| Frame rate and delay | Step 5; rendering runs at 50 Hz, so a sensor period of 1/30 s would really give 25 Hz |

- **Latency:** my earlier 30-60 ms was a guess. The parkour Go2 config trains with 80-142 ms and a 10 Hz refresh, so the default range
  is 40-140 ms until you measure it.
- **Two interchangeable backends:**
  - **`raycast` (training default):** Isaac Lab's `RayCasterCamera`. It casts rays at the terrain mesh, needs no renderer or
    `--enable_cameras`, and its docs describe it as faster. It sees only terrain, which is valid here because the arm and head are
    out of view.
  - **`rtx` (checks and play):** `TiledCamera`, which sees the robot too.
  - Both must give the same image at the same pose, and both go through the same noise code. That is also the strongest test that the mount is right.
- **Isaac's own stereo sensor** (`SingleViewDepthSensor`, in our 5.1 install) has baseline and noise settings but is a single-camera
  class (RTX only, hand-tuned), so it is at most a reference for tuning our noise.

### Speed and GPU memory
Measured with `src/env/tools/bench_depth.py` (headless, zero actions, 60 timed steps after 10 warm-up) on the RTX A4500 **while another
job was using the same GPU** (about 7 GB and 40% busy), so read these as pessimistic and noisy, and use them for ratios, not absolutes.
GPU memory is left out: it is the drop in free memory, which the other job's allocations corrupt (one row came out negative).

| Backend | Envs | Camera only (ms/step) | + sensor noise term (ms/step) | Noise term alone (ms/step) |
|---|---|---|---|---|
| raycast | 256 | 79 | 94 | 4.2 |
| raycast | 1024 | 139 | 233 | 15 |
| raycast | 2048 | 288 | 415 | 30 |
| rtx | 256 | 111 | 122 | 4.2 |
| rtx | 1024, 2048 | out of memory / crashed with the other job resident | | |

- The last column times just `apply_sensor_noise` (plus 0.4-0.9 ms for the frame-rate/latency stream) on the GPU in isolation; the
  "+ noise term" column is the whole env step, so its difference includes the interference from the other job.
- The noise term is about 5-10% of a step. It does its maths in float64 (to keep quantization steps identical to the numpy
  reference), which an A4500 runs at a small fraction of float32 speed; float32 is the first thing to try if it matters.
- `rtx` is the expensive backend (and the one that ran out of memory); training uses `raycast`.
- Re-run on an idle GPU before quoting these.

### Step 3a.1: realistic holes (2026-12-17, superseded by 3a.2)
A first rework added a depth-dependent dropout curve, patch sizes `blob_*` and the left occlusion band, and then the occlusion shadow
(`occlusion_shadow_mask`, which replaced `edge_dropout_rel`, and which stays). Its dropout curve and patches were **wrong**; see 3a.2.
The left strip (`occlusion_margin_px` 1.457) and the shadow model are unchanged.

### Step 3a.2: speckle and dead areas are different things (done 2026-12-18)
**What was wrong.** The 3a.1 fit counted every missing floor pixel as random dropout. Looking at the recording
(`session2`, a generic concrete floor, camera about 0.5 m up) at the sensor's own resolution, the missing pixels are two unrelated
kinds, told apart by the size of the connected hole (at most 100 sensor pixels = speckle):

| Distance | Small holes (speckle) | Large dead areas | What 3a.1 dropped |
|---|---|---|---|
| 0.57 m | 0.0% | 33% | 2% |
| 0.69 m | 0.1% | 19% | 2% |
| 0.85 m | 0.4% | 8% | 4% |
| 1.08 m | 0.9% | 9% | 9% |
| 1.37 m | 2.1% | 23% | 22% |
| 1.74 m | 4.1% | 52% | 54% |

So the model was dropping 10-30 times more random pixels than the sensor does and, with patch sizes of 64×16 px fitted to
the dead areas, made them blocky. The live window then looked far holier than RealSense Viewer. The depth error was also too grainy:
on the real floor it is 0.58 correlated 9 sensor pixels (2 policy pixels) apart along rows, 0.33 down columns.

**Model now** (all in `depth_math.py` and its GPU twin, `depth_math_torch.py`):
1. **Speckle:** `p(z) = dropout_scale · dropout_1m · z^dropout_exp`, one pixel at a time, redrawn every frame (`speckle_mask`).
   The `blob_*` keys, `anisotropic_speckle_mask` and `distance_scaled_speckle_mask` are gone.
2. **Blotchy depth error:** `smooth_noise` blurs the disparity noise with a Gaussian of `noise_corr_px` policy pixels and rescales it so
   `disparity_px` is still the error per pixel; it is generated with padding, so the image edges are as noisy as the middle.
3. **Dead areas:** `dead_patch_mask` / `dead_patch_masks` draw 1-3 irregular smooth-edged regions covering `dead_patch_coverage` of the
   image, three in four centred near a border. `mdp.DepthImage` gives a fraction `dead_patch_prob` of episodes (0.2) a set, keeps it for
   `dead_patch_hold_s` (0.5-2 s) and then moves it; a reset draws again. The live window shows none.

**Fit** (`depth_fit.floor_hole_fit`, `fit_noise_correlation`; `fit_depth_noise.py --floor`): holes are labelled at the sensor's resolution;
the speckle curve is fitted to the small ones only, the dead areas are reported, not fitted (`patch_coverage_median` 18%, 90th
percentile 31%, in every frame of the clip). Fitted on 55 floor frames: `dropout_1m` 0.0073, `dropout_exp` 3.17 (from 0.95 m out),
`noise_corr_px` 1.1, `occlusion_margin_px` 1.457. Tests include the one that would have caught the mistake: a synthetic floor with
1-2% speckle and large dead areas must give back the speckle curve and report the areas separately.

**Result** (Isaac `DepthImage` over a flat floor from the robot's camera, 300 frames, dead areas off, against the recording):

| Distance | Small holes, real | Small holes, Isaac |
|---|---|---|
| 0.69 m | 0.09% | 0.2% |
| 0.85 m | 0.42% | 0.4% |
| 1.08 m | 0.88% | 0.9% |
| 1.37 m | 2.10% | 2.1% |
| 1.74 m | 4.12% | 4.8% |
| single-pixel share of the holes | 82% | 90% |
| depth-error correlation at 2 policy px | 0.58 along rows, 0.33 down columns | 0.43 |

Every bin within 0.7 percentage points. Picture: [holes_real_vs_isaac.png](../logs/perception_check/holes_real_vs_isaac.png) (the real clip
and the sim, both 106×60 in the same Jet colours over 0.28-2.0 m).

**Comparing with RealSense Viewer.** The two windows cannot look alike: the Viewer shows 480×270 or 848×480 out to about 12 m (its colour
scale is 0-4 m, autoscaled); the policy sees 106×60 cut at 2.0 m. `src/deploy/tools/replay_realsense_clip.py` plays a recording through the
robot's own preprocessing (nearest-pixel resize, range cut) into a second camera window, so you compare the real stream and the sim
stream as the network would see them; the window now states its colour range.

**Not modelled / known limits.**
- **The dead areas are not all "at the border".** By distance they are U-shaped (33% at 0.57 m, 8% at 1 m, 52% at 1.74 m): beyond
  about 1.5 m on this floor the stereo match fails over large ragged areas, a far-range loss that depends on the floor's texture and
  the light (the clean scene in the second RealSense Viewer screenshot reaches many metres). The disc-like patches above do not look
  like it. A per-episode far limit with a ragged edge would be the next refinement.
- The depth error is blotchier along rows (1.35 policy px) than down columns (0.95): one number is used (1.1).
- Under 0.7 m the real floor loses far more than speckle; the large-patch layer covers some of it.
- One concrete floor; `disparity_px` 0.08 until a held-still wall clip exists (this clip gives about 0.06).

**Status 2026-12-18:** the user compared the live windows (replayed real clip against the sim) and judged the new feed "much better".
Planned refinements, not started, in this order:
1. *Far-range loss:* per episode, a ragged far limit (a distance per image column, wobbling around a random mean of 1.5-2.0 m) beyond which
   pixels are dead, replacing part of the disc patches; fit its mean and wobble from the share of large dead areas by distance (above).
2. *Row/column blur:* separate `noise_corr_px` for rows (1.35) and columns (0.95).
3. *Refit on the clean scene:* a 10 s recording of the textured floor at the real mounting height (`extract_realsense_bag.py`, then
   `fit_depth_noise.py --floor`), then re-check with `replay_realsense_clip.py`.
The training terrain (Part 4a) follows this work.

**Far clip (2026-12-18).** For a robot at up to 1 m/s the policy needs about 1-1.5 m of floor ahead of the feet (a gait cycle is 0.4 s, the
camera adds 0.04-0.14 s). With the camera 0.46 m up, tilted 23° and 0.29 m ahead of the base, a far clip of 2.0 m is 2.3 m of floor ahead
(2.3 s), the depth error is 2.7 cm and 7% of the pixels are speckle; at 3 m they are 6 cm and 24%, at 4 m 11 cm and 59%. A 12 cm step covers
3.4 image rows at 2 m and 2.3 at 3 m; a 5 cm step is below the depth error from about 3 m. A longer clip would also show the real camera
walls and objects the ray-cast sim never draws. **Keep `far: 2.0`;** if wanted, compare 1.5 / 2.0 / 3.0 m in the Step 9 ablation.

### Step 3b (later): MuJoCo depth
A MuJoCo camera at the mount pose with `mujoco.Renderer` depth (needs headless EGL in the sim2sim container), resized to 106×60 and fed
through the same `depth_math` path, writing the live-feed folder format so the same window shows it. Isaac and MuJoCo must agree within
1 cm away from edges. Not built; Isaac training does not wait for it.

---

## Part 4. Steps
Each step is test-first, runs in the testing container, and ends in local commits.

| Step | Work | Done when |
|---|---|---|
| **0. Clean base** (Plan 0) | Commit, integrate, test and push the pending work; create `perceptive_locomotion` | Health check green, `development` pushed, tree clean |
| **1. Configuration** (Part 1) | Sensor file and loader, `perception:` block, CLI flags, `finalize_cfg`, `--profile` in play and sim2sim, manifest | Every existing profile resolves exactly as before (parity test); a CLI mount change reaches the sensor |
| **2. Camera transform** (Part 2) | `camera_math.py`, mount in the base frame, new D435 model, live pose marker, calibration tool | Wall distance is correct; floor fit recovers the mount to ±5 mm / ±0.5°; model and sensor aligned; **all hold while the robot turns and pitches**. You check the view |
| **3a. RealSense model, Isaac** (Part 3) | Both Isaac backends, shared `depth_math.py` + GPU twin, `DepthImage` with fps, latency and noise, fit to a recording, Jet live window | Noise matches the formula and the recording's character on both backends; speed and VRAM table at 256-2048 envs |
| **3b. RealSense model, MuJoCo** (later) | MuJoCo depth through the same `depth_math` | Isaac and MuJoCo agree within 1 cm away from edges |
| **4. Terrain and rewards** (Part 4a) | Height-field terrain types, 5 cm resolution, ground-relative rewards and slope posture, new curriculum, MuJoCo export | Each type's difficulty rises per row; rewards unchanged on flat ground; you review the pictures first |
| **5. Warm start and evaluation** | `warm_start` key, `eval_terrain.py` | iter4's actions reproduced to 1e-6; **iter4 scored on the new terrain** as the baseline |
| **6. Train A** (blind) | `rough_a.yaml` | Flat tracking within 5% of iter4, better on rough |
| **7. Train B** (critic sees terrain) | Critic heightmap encoder, `rough_b_critic.yaml` | At least as good as A |
| **8. Depth network** | CNN, GRU, iter4 MLP with zeroed new inputs, export, depth policy running in sim2sim | Iteration-0 actions equal B's; export matches over 50 steps, also in MuJoCo |
| **9. Train C** (depth) | `rough_c_vision.yaml`, then no-GRU and DeFM comparisons | Beats B on rough in Isaac **and MuJoCo**; worse when depth is zeroed |
| **10. Deploy** | RealSense stream, deploy profile, fallback to the blind policy | Rig tests per `Checklist.md` |

**Isaac Lab / RSL-RL details these steps must handle** (found by reading the installed code):
- The stock random-rough terrain ignores difficulty, and the generator's first row is not quite flat. Both need small custom classes.
- Uniform coverage needs the generator's ordered grid with the level curriculum switched off.
- A 40 s walk crosses several tiles, so evaluation must score the tile under the robot, not the spawn tile.
- RSL-RL crashes if only the actor is recurrent, unless the critic returns a dummy hidden state.
- The teacher-student fallback needs a custom student class, because the stock one rejects images.

**Training time:** A is about 10 h for 5000 iterations at iter5's measured ~7 s/iteration, plus ray-caster cost. I can't estimate C until
step 3's speed table exists.

## Part 4a. Training terrain (planned 2026-12-17)

**Why.** Today half the tiles are flat and the rest have 2-6 cm bumps every 10 cm, which a blind policy walks over; difficulty is
ignored and the height and foot rewards use world z. The depth policy needs ground where looking ahead helps: bigger highs and lows,
hills, slopes up and down, and short runs of steps. This replaces the earlier "no stairs, equal coverage" terrain in Part 5 §4A.

**Decisions (yours, 2026-12-17).** Steps are 3-12 cm high, 1-4 in a row; long staircases stay out of scope. On a slope the body follows
the ground, with protection against slipping. Difficulty is a curriculum with a fixed share of flat ground.

### The terrain
A grid of 8 x 8 m tiles, 10 rows (difficulty) x 20 columns (type). All values are profile settings.

| Type | Columns | Easiest to hardest | What depth adds |
|---|---|---|---|
| Flat | 3 (15%) | flat | Keeps flat walking intact |
| Rough, two scales | 4 (20%) | fine bumps 2-6 cm on top of 0-16 cm highs and lows about 0.8 m apart | Where to place the feet |
| Hills and valleys, dunes (reworked 2026-12-18) | 1 (5%) | about 28 overlapping hills and valleys per tile (`n_dunes`) at the hardest row, five kinds (rounded, pointy, tapered with a steep side and a long tail, ridges, flat-topped), each at its own angle and steepness: a dune's width is set so its own steepest face is 45-100% of `max_slope`, so slope varies from gentle to the 0.30 limit; where dunes overlap steeper than that only the spot is shaved (`limit_local_slope`) | Slope that keeps changing, mixed crests, ground that rises and falls under the feet |
| Rough hills and valleys (added 2026-12-18) | 1 (5%) | the same dunes with up to 20 cm of fine bumps on top (the slope limit is for the dunes, not the bumps) | Foot placement on ground whose slope changes |
| Smooth slopes | 2 (10%) | 0 to 0.30 (17°), one up, one down | When the slope starts and ends |
| Rough slopes | 3 (15%) | 0 to 0.25 (14°) with 2-4 cm bumps, up and down | Both of the above |
| Steps | 4 (20%) | 1-4 steps, 3-12 cm high, 25-45 cm deep; two columns up, two down | **The main one:** a blind robot only finds a step by hitting it |
| Low blocks and kerbs | 1 (5%) | 3-12 cm: blocks 0.4-1.2 m wide (some with a second tier), kerbs 15-30 cm wide and 1.5-4 m long at any angle, and fields of 4-8 small posts of different heights; the mix grows with difficulty | Isolated obstacles, ridges to step over, where to put each foot |
| **Gaps** (added 2026-12-18) | 2 (10%) | five kinds: trenches and pits (always), bridged trenches (from difficulty 0.25), double trenches 60-90 cm apart (0.4), moats with 3-5 stepping stones (0.5); 5 to 25 cm wide, depths from 10 cm to 30 cm, vertical walls, 40 cm of ground between gaps and from the pad and edge | A hole is only visible from the top edge of its far wall: a 10 cm gap is under one image row at 2 m, 2-3 rows at 1 m |

- **Random layout:** step count, step depth and edge position vary per tile, so a blind policy cannot memorise them.
- **Spawn and seams:** robots start on a flat pad at the tile centre (`tile.pad_m`, 1.2 m since 2026-12-18, was 2 m) (flat on slopes, steps and blocks). Every tile returns to z = 0 at its edge:
  slopes and steps climb and come back down in square rings around the pad (a short ramp on a 48 cm stair would be a cliff), hills and rough ground fade out.
- **Resolution:** 5 cm instead of 10 cm, so step edges of 4 cm and up stay vertical; at 10 cm, steps under 7.5 cm turn into ramps. That is about
  10M triangles against about 6.6M today. Memory and start-up time are measured before committing.
- **One format:** everything is a height field, so the same tiles can be exported to MuJoCo.

### `terrain.yaml`: the one place that sets the terrain mix (added 2026-12-18)
A file `src/env/quadruped_go2_locomotion/terrains/terrain.yaml` decides what a training run gets; a profile names which file to use
(default this one), so recipes can keep their own copies. It holds:

| Key | Meaning |
|---|---|
| `tile`: `size_m`, `resolution_m`, `rows`, `columns`, `pad_m` | Tile size (8), cell size (0.05), difficulty rows (10), columns (20) and the side of the flat spawn square (1.0 to 3.5 m; 1.2 in the shipped file, 2.0 if the key is left out) |
| `types.<name>.enabled` | `false` removes the type completely: it gets no columns and never appears |
| `types.<name>.weight` | Share of the tiles. Weights of the enabled types are normalised to 100% and turned into whole columns by largest remainder, so `steps: 4, gaps: 1` is 80/20 whatever the sum |
| `types.<name>.difficulty` | `[lo, hi]` slice of the 0-1 scale this type uses across the rows (a type can be capped at 0.5) |
| `types.<name>.params` | The shape's limits: step height and count, gap width and depth, slope grade, block height, hill height, and so on (the numbers in the table above are the defaults) |
| `curriculum`: `enabled`, `start_row`, `flat_share_floor` | Row robots start on and the least share of flat tiles kept whatever else is set |

On load it checks that every name is known, that at least one type is enabled, that `flat_share_floor` is met, and it prints the resulting
grid (columns per type) and the percentage of tiles, so a run's log states its terrain mix. The same file is written into the run's
`params/` folder (next to `env.yaml`) so a checkpoint always knows the terrain it was trained on, and play and sim2sim read it back. Turning
a type off and changing weights needs no code change; changing a shape's limits is a `params` edit. Built in milestone 2, together with the grid.

#### What each type looks like
Made by `src/env/tools/preview_terrain.py` (seed 0, host python, no Isaac). Per difficulty 0, 0.5 and 1: a lit 3D view (heights drawn 3 times taller), a top view (blue down, red up, dark navy = 8 cm or deeper, dashed square = the spawn pad, `tile.pad_m`) and a side view at true scale with a Go2 drawn beside it.

![All types at difficulty 1](images/terrain/all_types.png)

**Flat: the baseline.**

![flat](images/terrain/flat.png)

**Rough, two scales: slow highs and lows under fine bumps.**

![rough_two_scale](images/terrain/rough_two_scale.png)

**Hills and valleys: smooth mounds and dips, slope at most 0.30.**

![hills_valleys](images/terrain/hills_valleys.png)

**Rough hills and valleys: the same hills with fine bumps.**

![rough_hills_valleys](images/terrain/rough_hills_valleys.png)

**Smooth slope: a ring that climbs and returns, here up first.**

![smooth_slope](images/terrain/smooth_slope.png)

**Rough slope: the same with bumps, up to 0.25.**

![rough_slope](images/terrain/rough_slope.png)

**Steps: 1 to 4 risers of 3 to 12 cm, up and back down in rings.**

![steps](images/terrain/steps.png)

**Blocks and kerbs: blocks with tiers, kerbs and post fields.**

![blocks_kerbs](images/terrain/blocks_kerbs.png)

**Gaps: trenches, pits, bridged and double trenches, stone fields.**

![gaps](images/terrain/gaps.png)

#### What the 106x60 depth feed makes of the terrain
Ray-cast camera (geometry only, no noise), robot standing at the pad edge looking out over the hardest row, gray = white at 0.28 m to black at 2.0 m (the live window's left pane), Jet beside it:

![depth feed of each terrain type](images/terrain/depth_view.png)

Read from the pictures: fine roughness (4-20 cm bumps) and slope changes show clearly; steps show as bands; blocks and kerbs show as edges. The top 35-40% of the image is black, because the floor beyond 2 m is cut, so only the lower rows carry terrain. Gaps appear only as dark notches near the far end of the range, and a narrow trench is a row or two; this is the case where the feed is thin, and it is why gap widths start at 5 cm only on the easy rows. Without noise; the training view adds the D435 model on top.

**Density (2026-12-18).** Blocks and kerbs cover about 18% (difficulty 0) to 25% (difficulty 1) of the ground outside the pad, gaps about 2% to 11%
(trenches are thin, so area undersells them; a tile at difficulty 1 holds about 25 gaps). Counts are in `height_fields.py` and move into `terrain.yaml` `params`.

### Following the slope without slipping
On an even slope the friction needed is the slope itself, whatever the posture; posture only changes how the load is shared (following the slope moves the
centre of mass about 10 cm downhill at 17°). So: slope limit 0.30 (the lowest sliding friction in training is 0.40, a 33% margin; at 0.40 there would be none);
a `slope_follow` setting from 0 (level) to 1 (parallel), default 1.0, with 0.7 as the fallback if the robot slips or tips; the foot-sliding penalty stays;
evaluation reports slip distance by slope and friction; friction stays randomised, so slippery and steep occur together. Pitch and lean commands become
relative to the ground; **on flat ground nothing changes**, and the robot needs no new input.

### Rewards that work off flat ground
Ground height comes from ray-casts in simulation. Rewards use it; the actor never sees it.

| Term | Change |
|---|---|
| Base height | Measured from the mean ground height under the body |
| `foot_lift`, `foot_swing_clearance` | Measured from the ground under each foot |
| Pitch and lean tracking | Relative to a plane fitted to the ground under the robot, times `slope_follow` |
| New: foot stumble | Penalises a foot hitting something sideways, such as a step face |
| Gaps | Base height uses the median ground under the body and foot clearance the surrounding surface, so hovering over a hole earns nothing; a foot that drops in gets its own penalty |

### Curriculum and commands
- **New curriculum term.** The existing `terrain_levels_vel` compares distance from the start with the last command; commands change every 10 s, so a robot
  that walks well but turns around would be sent to easier ground. Up a level: survived and covered at least 80% of the commanded distance. Down: fell, or
  covered less than 50%. Standing episodes change nothing. Levels are logged per terrain type and saved with checkpoints as today.
- **Commands on non-flat tiles.** The camera only looks forward, so backward and sideways walking is blind there: limit them to 0.3 m/s and scale pitch/lean
  commands by 0.3. Flat tiles keep the full range.
- **Lookahead.** The camera sees flat ground from about 0.36 m to 2 m ahead, under 2 s at 1 m/s. Rear feet reach a step after it has left the image,
  which is why step 8's network needs memory (the GRU).

### Files
New `terrains/height_fields.py` (numpy shapes) and `terrains/terrain_cfg.py` (Isaac Lab config classes, the grid); new `mdp/terrain_relative.py`
(ground height, plane fit, relative pitch/lean); `mdp/rewards.py`, `mdp/curriculums.py`, `mdp/commands.py` changed with off-by-default options;
new `rough_env_cfg.py` and task `Quadruped-Locomotion-Go2-Rough` (+ `-Play`), blind, which `vision_env_cfg.py` inherits so blind and depth policies
train on the same ground; new `src/env/tools/preview_terrain.py` (pictures of every type at easy, medium and hard, with the depth camera's view).
**The existing `Quadruped-Locomotion-Go2` task and its profiles do not change.**

### Status (2026-12-18)
Built and tested: the shapes (`terrains/height_fields.py`, with every limit an argument), `terrains/terrain.yaml` + `terrain_config.py` (on/off, weights to columns, difficulty slices, limits, flat-share floor, summary and `dump`), the Isaac wrapper `terrain_cfg.py` (one `ColumnTerrainCfg` per type and variant, ordered 10 x 20 grid at 5 cm) and the blind tasks `Quadruped-Locomotion-Go2-Rough` / `-Rough-Play` (`rough_env_cfg.py`, terrain read when the env is built so a profile can set `env.terrain_config`; `null` keeps a caller's own terrain). `Quadruped-Locomotion-Go2-Rough-Vision` now inherits the Rough task, so blind and depth policies train on the same ground. `terrains/flat.yaml` is a flat-only grid for geometry checks. Robots start on any row and column for now (`terrain_levels` is off until the new curriculum).
Measured with the default mix at 2048 robots (shared GPU): the grid takes 12 s to generate and holds 5.2 M vertices / 10.2 M triangles; the env builds in 51 s and uses about 4 GB more GPU memory than before it existed.
Not built yet: ground-relative rewards and slope posture (3), the curriculum and command limits (4), MuJoCo export (5), and writing the resolved `terrain.yaml` into each run's `params/` (needs a `train.py` change).

**Later the same day (hills, pad, image size).**
- **`height_m` did nothing on the hills.** The slope limit (`max_slope` 0.30) silently scaled every hill back to the same 0.29 m peak to peak whatever `height_m` was. The hills are now dunes, so it takes effect: about 0.6 m peak to peak at 0.4, about 0.8 m at 0.8 with 28 dunes (8 seeds, 1.2 m pad). Above about 0.4 it adds little, because one 8 m tile holds about 0.65 m at slope 0.30; for taller or steeper ground raise `max_slope` (faces above about 0.35 slip at the lowest friction we train with, 0.40).
- **Dunes (`hills_valleys`, `rough_hills_valleys`).** `n_dunes` (default 28, set in `terrain.yaml`) overlapping hills and valleys per tile, five kinds (rounded, pointy, tapered, ridge, flat-topped), each sized so its own steepest face is 45-100% of the limit: median slope about 0.1-0.14, steepest faces at 0.30. Overlaps are shaved locally (`limit_local_slope`), not by scaling the tile. The ground still has to return to 0 at the pad and the edge, so the dunes tend to ring the pad; the fade there is 1 m.
- **Spawn pad.** `tile.pad_m` (1.2 m shipped, 2.0 if absent, 1.0 to 3.5 allowed) replaces the fixed 2 m square. Isaac Lab takes the spawn height from the highest point of the central 2 m, which would drop robots from above anything inside a smaller pad's surroundings, so `terrain_cfg.py` carries a copy of its wrapper that reads the pad.
- **Depth image size in the literature.** Policies get a small image after downsampling: 48x64 (humanoid parkour on an H1 with a RealSense D435i, ViSiR-Parkour), 48x48 (SoloParkour), 64x36 cropped to 32x18 (TTT-Parkour on a G1). Ours is 106x60, so already larger. Most groups use RealSense D435-class stereo cameras (ANYmal uses four D435s or two LiDARs, and feeds an elevation map) and cope with the noise by training on noisy or privileged data and simulating the D435 noise; I found no explicit hole filling, and no one who fits the noise to a recording as we do. I could not confirm the camera model for the original Robot Parkour Learning and Extreme Parkour papers from search alone.
- Tests: host 97 in `test_height_fields.py` and `test_terrain_config.py` (new: dunes, hill height, spawn pad), Isaac `test_terrain_isaac.py` 8 (new: features start inside the old 2 m square, spawn origins stay at z = 0).

Camera finding while doing this: the ray-cast depth camera honours the measured principal point (cx 53.6 px at 106 wide) but the RTX camera has it at the image centre (53.0), a 0.6 px difference; `test_camera_isaac.py` now computes the expected wall depth per pixel for each backend. This was also the cause of the repeatable -30 degree wall-distance failure (the test assumed the principal ray, not the pixels it read).

**Rewards and curriculum built (2026-12-18, Rough task only; the flat task is untouched).**
- Ground tables: `mdp/terrain_reference.py` ray-casts the terrain mesh once on a 5 cm grid (ground, surface with gaps filled, 5 cm edge strips on steps, kerbs and gaps); `mdp/terrain_relative.py` has the maths (plane fit on a 0.6 x 0.4 m patch, ground pitch and roll, stumble rule, edge count).
- Rewards (`mdp/terrain_rewards.py`, switched on by `apply_ground_rewards` in `rough_env_cfg.py`): height, pitch and lean follow the fitted plane and relax off flat tiles; vertical speed x0.5 off flat; foot lift and swing clearance measure above the highest ground within 7 cm; new `foot_stumble` (-3) and `foot_edge` (-2, from level 4); thigh contact (-3). The foot contact sensor keeps 4 physics steps. Weights are starting values for Step 6.
- Spawn range is now `pad_m/2 - 0.35` (+-0.25 m at 1.2 m).
- Curriculum: `terrain_levels_progress` (up at >=80% of the commanded distance covered along the command, down on a fall or <50%, unchanged when standing), robots start on rows 0..`start_row` (3); off-flat command limits (backward/sideways 0.3 m/s, pitch/lean x0.3) are built but OFF (`commands.limit_off_flat`), to be switched on later; `terrain.yaml` `curriculum:` has `enabled` and `start_row`; each run writes `params/terrain.yaml`.
- Checked: host `test_terrain_relative.py` (16), `test_terrain_curriculum.py` (13), `test_terrain_config.py`; Isaac `test_terrain_isaac.py` 13, vision 18, `profile-isaac-resolution` 22; a 50-iteration, 512-robot smoke run with finite rewards and per-type levels logged. Not done: speed check at 2048 robots, and the logged `actual_height/pitch/lean` are still world-relative.

**Speed at 2048 robots (2026-12-18, RTX A4500, last 20 of 25 iterations, collection + learning).** Flat task 7.29 s/iteration, 6.2 GB; Rough, blind critic 8.10 s (+11%), 6.8 GB;
Rough with the heightmap critic 7.98 s, 6.8 GB (the `terrain` group is computed whichever critic reads it, so B costs the same as A). The +11% over the flat task misses the 5% target.

**Profile (2026-12-21, 2048 robots, per `env.step`, zero-ish actions).** The Rough extra was small (+12 ms of 245); the real cost was in both tasks: three foot reward terms (`foot_lift_exp`,
`foot_sliding_exp`, `stand_still_default_pose`) took ~186 of ~245 ms because every call read `ContactSensor.body_names`, which asks the PhysX view for all prim paths (~34 ms per read,
5 reads per step). Fix: `mdp/sensor_names.py` reads the names once per sensor. Reward values are unchanged. After the fix: flat 85.1 ms/step, Rough 83.7 ms/step (rewards ~20 ms, physics ~50 ms),
i.e. ~2.9x faster and no Rough penalty. Second fix: `foot_lift_exp` still cost ~12 ms because `body_com_pose_w` re-reads every body's COM offset from PhysX (`get_coms`, a CPU round trip) each step.
`mdp/foot_pose.py` reads the foot offsets once per asset and computes `link_pos + rotate(link_quat, offset)` (the only COM randomisation is on the base; call `foot_pose.forget(asset)` if a
future event moves a foot COM). Used by `foot_lift_exp`, `foot_swing_clearance`, `foot_height_above_ground` and `foot_edge`; an Isaac test checks it equals `body_com_pose_w` to 1e-4 through resets.
Rough: `foot_lift` 11.8 -> 1.3 ms, step 83.7 -> 74.7 ms (total from 257 ms: 3.4x).

**Terrain baseline (2026-12-21): the two committed policies on the Rough terrain, no terrain training.** Scored by `src/play/eval_terrain.py` (scoring rules in `src/play/terrain_scoring.py`):
20 terrain columns x rows 0, 2, 5, 7, 9 x 2 robots at each tile centre, seed 0; scripted command 6 s forward at 0.6 m/s, 4 s turn at 0.8 rad/s, 4 s stand; every step is credited to the tile under the
robot. A visit succeeds if the robot did not fall and covered at least 80% of the distance commanded on that tile. `realistic` = pushes, force kicks and action latency at full strength (start-up parameter
randomisation not applied). Tables and CSVs: `logs/perception_check/terrain_baseline/` (gitignored).

| Model | Condition | Success, all | Falls | Success, rows 0 and 2 | Success, rows 5-9 |
|---|---|---|---|---|---|
| obs_stacking_with_height (288) | clean | 52% | 48% | 82% | 31% |
| obs_stacking_with_height (288) | realistic | 48% | 50% | 75% | 29% |
| iter4_realistic (47) | clean | 45% | 20% | 69% | 29% |
| iter4_realistic (47) | realistic | 47% | 22% | 75% | 28% |

By type (obs-stacking, clean): flat, hills_valleys and smooth slopes 100% on every row; steps up and down 100% on row 0 and 0% from row 2; gaps 100% on row 0 and 0-50% above; blocks_kerbs 100% to row 2 and 0% from row 5;
rough slopes, rough two-scale and rough hills 0% from row 5. iter4 gives the same picture but fails differently: it mostly stalls instead of falling (20% falls vs 48%).
**Gate result: passed.** Both blind policies are perfect on flat ground and the smooth terrain and fail on steps, gaps, blocks and rough ground from row 2-5 up, so the terrain is hard enough to need
perception (and not so hard that nothing passes: row 0 of every type is solved). Unknown until trained: how many of the hard rows a blind policy can learn, which is what Train A will show.

### Train C network (built 2026-12-21, step 8, raw depth image)
`rough_c_vision.yaml` (Rough-Vision task, `perception:` block): the **actor** reads the D435-realistic depth image, the **critic** keeps B's privileged `[critic, terrain]` (501) and is dropped at deploy.
```
actor : depth 106x60 --CNN(2ch: depth/far + has-reading mask)--> 32-d latent (+) 288 stacked proprio --GRU(256)--> MLP [256,512,128] --> 12 actions
critic: [critic, terrain] 501 --GRU(256)--> MLP [256,512,128] --> value
```
- `agents/actor_critic_depth.py`: `DepthEncoder` and `ActorCriticDepthRecurrent` (subclass of RSL-RL's `ActorCriticRecurrent`; stepping, the update's masked batch mode and hidden-state reset are inherited). `register_with_runner()` puts the class where RSL-RL's `eval(class_name)` finds it (called by `train.py`; play, eval and export will need the same call).
- `mdp.DepthImageFlat` and the `depth` observation group (`vision_env_cfg.DepthObsCfg`, one frame, flat 6360 values, added by `finalize_cfg`). `PPORunnerVisionCfg` / `RslRlPpoActorCriticDepthCfg` in `agents/rsl_rl_ppo_cfg.py`; the Vision tasks use them.
- Normalisation is off for both actor proprio and critic, as in A and B (they resolve the flags to unset), so only the critic input and the depth differ between A, B and C. Image size is checked three times: config vs sensor in the constructor and in `check_profile.py`, and the width guard in `test_profile_isaac.py` (actor 288+32, critic 501).
- Tests: `test_actor_critic_depth.py` (16, CPU), the depth group in `test_vision_env_isaac.py`, profile guards; a 3-iteration smoke run trained with finite losses (GRU(320,256) actor, GRU(501,256) critic). Memory note: the rollout buffer keeps 6360 floats per env per step for the image.
- **Starts from random weights.** Not done yet, by choice: **warm start from pre-trained weights (new task)**. Options, in order of cost: (1) seed the actor MLP and the critic from Train B's checkpoint (the critic is identical in shape; the actor MLP's first layer takes the GRU output, so the GRU is initialised to pass the proprio through and the depth latent starts at zero influence), then compare against the from-scratch run on rough ground; (2) the same from iter4 (the plan's "iter4 MLP with zeroed new inputs", gate: iteration-0 actions equal the parent's); (3) a pre-trained image encoder (`defm_resnet18`, `defm_effnet_b0`) as the step 9 comparison. Needs the `warm_start` profile key (step 5) first.

### Order of work (tests first)
1. Shapes and preview pictures (built 2026-12-18: `terrains/height_fields.py`, `tests/test_height_fields.py`, `tools/preview_terrain.py`, pictures in `logs/perception_check/terrain_preview/`); **you look at them before I go further.**
2. `terrain.yaml` and its loader (types on/off, weights, difficulty slices, limits), the grid, the Rough task, memory and speed measurement at 2048 robots.
3. Ground-relative rewards and slope posture (built 2026-12-18).
4. Curriculum and command limits (built 2026-12-18).
5. MuJoCo export and `--terrain` in sim2sim.

### Verification
Shapes (host): heights, slopes and step counts match the settings, harder rows are harder, edges are at 0, pads are flat. Rewards (host): equal to
today's values on flat ground, correct on a made-up slope and step. Curriculum (host): walks well and turns back moves up, falls moves down, standing stays.
Isaac (throwaway container): right types in the grid, ray heights match the mesh, a step shows in the depth image at the right distance, nothing falls
through. `profile-isaac-resolution` stays green. **Does it need depth?** Score iter4 per type and level: it should do well on easy rows and fail on hard
steps; if it passes everything the terrain is too easy to teach depth. The final proof is step 9: the depth policy beats the blind one and gets worse
when its depth image is blanked.

## What I need from you
| When | What |
|---|---|
| Before the bracket is fixed | Whether x ≈ 0.29 m, 23° is mountable in front of the arm |
| Any time | `rs-enumerate-devices -c` output (lens values and supported frame rates) |
| **Before step 9** | ~30 depth frames of a flat floor with the robot standing, plus tape-measured x and y. The long C run waits for this, since the policy is tied to its camera pose |

## Working rules
- **Training launches are yours.** I run smoke tests and give you the command.
- **Git:** the `development` push in Plan 0 is the only push this plan covers. Commits on `perceptive_locomotion` stay local until you
  ask, and I ask before merging or deleting any branch.
- **No edits under `src/env/` in this checkout during a run.** I use a separate git worktree then.

## Verification
- **Each step:** host `pytest`, container tests with `RUN_ISAAC_TESTS=1`, pre-commit.
- **Blind unaffected:** `profile-isaac-resolution` parity stays green and iter4's evaluation numbers are unchanged.
- **End to end:** iter4, A, B and C on one fixed `eval_terrain.py` course, plus `run_sim2sim_eval.sh --profile` on flat and rough ground.
- **Health check:** a new `perception-isaac` case holds the camera, model-alignment, backend and terrain tests, and the existing stage
  cases gain depth variants as each stage supports them.

---

# Part 5. Design detail

Written 2026-12-14, corrected 2026-12-16, merged into this file from the earlier design document. Section numbers (§) refer to this part.
Supersedes `docs/vision_staircase_plan.md` on `feature/stairs` for the current scope.
Source: `Go2_Visual_Terrain_Locomotion_Plan.pdf` (project plan), refined in review.

### Background
The project plan (`Go2_Visual_Terrain_Locomotion_Plan.pdf`) adds forward-facing RealSense depth to the Go2 policy. Scope for
now is **walking on plain and irregular surfaces using perception. Stairs are out of scope** and come later.

The starting checkpoint is iter4 (`models/11_18_26_iter4_realistic/model_24999.pt`):
- 47-input actor, 50-input critic, MLP [256,512,128] with ELU;
- kp40/kd0.8, raw observations (normalisation off).

Work packages:
- **A:** terrain-relative heights, stronger foot rewards, terrain from perfectly flat to extreme rough with equal coverage.
- **B:** a privileged critic with a terrain map, usable as a teacher.
- **C:** the actor gets the depth image.
- **D:** configure the network: pretrained CNN options, CNN + GRU + MLP, with iter4 weights reused for the MLP.
- **E:** train and test with the existing software suite.
- Also: how often the RealSense can provide visual feedback, given the 50 Hz policy (§3).

Decisions so far:
- **Camera:** the arm stays on the robot, so the camera moves forward of it and is tilted clearly down (§2). The real pose is still
  to be measured.
- **Compute:** undecided.
- **Training:** direct PPO, with teacher-student only behind a gate.

### 1. Where the perception work stands
Everything is on `feature/stairs` (`4501f1f` "WIP snapshot", then the `src/` layout merge `b8cc07a`). The design note is
`docs/vision_staircase_plan.md`. **No perception policy has ever been trained**: there are no `logs/rsl_rl/*stairs*|*vision*` runs as of 2026-12-14.

| Piece | State |
|---|---|
| Stairs env `quadruped_go2_locomotion_stairs_env_cfg.py` | Stair-only terrain. Out of scope now, but its camera and observation pieces are reusable. |
| D435 camera (`TiledCameraCfg`) | Intrinsics match the D435f (87° HFOV, 424×240 rendered at 106×60), 30 Hz, `distance_to_image_plane`. |
| **Camera mount** | **Unresolved.** The placeholders `(0,0,0.1)` on `Head_upper` with a 30° tilt were never checked. Two likely causes of the October confusion: the pose marker read `camera.data.quat_w_world`, which keeps the startup pose unless `update_latest_camera_pose=True`, and the RealSense USD appears to have about 20° of tilt built in. Both are checked in step 2 of the plan. |
| `mdp.DepthImage`, `modules/vision_actor_critic.py` (3-conv `DepthEncoder`, zero-column `load_blind_weights`), `modules/exporter.py`, `play.py` depth viewer, `train.py --warm_start`, height-scan critic group | Written but never run end to end. There is no GRU. |

- **Built for the old baseline:** it targets the October 50-dim blind policy and predates "profile is the configuration".
  - Its critic uses `generated_commands`, not `commands_obs`.
  - Its history and gain defaults are now the stacked 288-dim setup.
- **Plan for it:** port the reusable pieces with tests. Don't merge the snapshot.
- **A bug on `development` that matters for any non-flat terrain:**
  - `base_height_l1_pitch` (`mdp/rewards.py:133`), `foot_swing_clearance` (`:392`) and `foot_lift_exp` all use **world z**.
  - On rough ground that rewards and penalises the wrong thing.

### 2. Camera mount
**Starting pose, `base` to the depth origin: x 0.29, y 0.0175, z 0.1225 m, 23° down, no roll or yaw.** The sweep behind it is in
Part 2. It is a placeholder until calibration (item 4).

0. **Reference values from a community URDF**, checked against the source. They are not used directly, because in our robot model this
   position is inside the arm's base link: `abizovnuralem/go2_ros2_sdk`, `master`,
   `go2_robot_sdk/urdf/go2_with_realsense.urdf`, a plain URDF with fixed joints, fetched 2026-12-14.

   | Joint | Parent -> child | xyz (m) | rpy (rad) |
   |---|---|---|---|
   | `Head_upper_joint` | `base_link` -> `Head_upper` | 0.285, 0, 0.01 | 0, 0, 0 |
   | `camera_mount_joint` | `Head_upper` -> `camera_mount_link` | -0.0647, 0, 0.07 | 0, 0, 0 |
   | `realsense_d435i_joint` | `camera_mount_link` -> `camera_link` | 0, 0, 0.0425 | 0, 0.05, 0 |

   - **Composed `base_link` -> `camera_link`:** (0.2203, 0, 0.1225) m, pitched 2.9° down.
   - **Gaps in the file:**
     - `camera_link` uses the ROS body convention (x forward);
     - there are no optical or depth frames. In Intel's `realsense2_description`, `camera_link` is the nominal depth frame, at the
       left imager, 17.5 mm to the left of the housing centre;
     - the `front_camera` link is an unrelated placeholder.
   - **What it would see at 2.9°:**
     - The camera sits about 0.46 m above flat ground.
     - With the ~58° vertical FOV, the lowest ray meets the ground about 0.74 m ahead of the camera, roughly 0.75 m ahead of the
       front feet.
     - At 1 m/s that is about 0.75 s of preview, but the patch under the feet is never in view. Memory (the GRU) therefore
       matters even on rough ground.
     - At our 23° the first visible floor is about 0.37 m ahead of the lens.
   - **Checks:**
     - Isaac: the USD `Head_upper` offset from `base` equals (0.285, 0, 0.01), which confirms USD `base` = URDF `base_link`.
     - Pure test: composing the three joints reproduces the mount above.
1. **One configuration, in the base frame.** The mount (x, y, z, roll, pitch, yaw) is written once, in
   `src/common/sensors/d435_front.yaml`, and read by training, play, sim2sim and deploy.
   - The sensor uses Isaac Lab's `world` offset convention (+X forward, +Z up), so there is no hand-written OpenGL quaternion.
   - `mdp/camera_math.py` holds the remaining pose maths as pure functions.
2. **Pure tests:** zero mount looks along +X with image-up on +Z; pitch θ gives the axis (cosθ, 0, −sinθ); roll and yaw follow
   REP-103.
3. **Isaac test on the depth tensor, not the mesh** (`src/env/tests/test_camera_isaac.py`, `RUN_ISAAC_TESTS=1`):
   - the centre pixel facing a wall at a known distance matches the analytic z-depth;
   - a floor-plane fit recovers the camera height and pitch to ±5 mm / ±0.5°;
   - both hold while the robot turns and pitches.
4. **Hardware calibration** (`src/deploy/tools/calibrate_camera_mount.py`):
   - Stand the robot on a flat floor in its default pose and record about 30 depth frames.
   - Fit the floor plane with RANSAC to get camera height, pitch and roll, using the same fit code as test 3.
   - Take x and y from a tape measure, with the starting pose above as the prior.
   - Output the mount block for the shared sensor file.
5. **Extrinsics randomisation:** ±1 cm / ±2° per env at reset, ramped by `difficulty_scale`.
6. **Self-occlusion:** at the starting pose neither the arm nor the head is in view from 15° to 30° tilt (computed from the meshes, with
   the arm in its default pose). Confirm it in the `rtx` view.
7. **D435 model:** a new asset made from Intel's official mesh, shown in Play only and driven by the same mount values as the sensor.

### 3. Visual feedback rate from the RealSense
- **Depth modes and frame rates** (Intel D400 datasheet, USB 3):
  - **Up to 90 fps:** the low and medium modes, including 848×480. Datasheet and third-party sources disagree on exactly which
    small modes reach 90 fps, and no source found confirms 480×270 or 424×240 at 90 fps.
  - **Up to 30 fps:** 1280×720.
  - **USB 2:** cuts these further.
  - **Confirm on the actual unit:** run `rs-enumerate-devices --compact` over the actual USB port. The firmware and the port decide what
    is available.
- **What this means at a 50 Hz policy (20 ms per step):**

  | Camera | New frame every | Frame age at a policy step (excl. pipeline latency) |
  |---|---|---|
  | 30 fps | 1.67 steps | 0 to 33 ms (frames repeat on about 40% of steps) |
  | 60 fps (recommended) | ~1 step | 0 to 17 ms |
  | 90 fps | <1 step | 0 to 11 ms (max exposure about 11 ms, so noisier in dim light) |

- **Recommendation:** 60 fps at 848×480 (a 90 fps-capable mode), downsampled onboard to the policy resolution. That gives a fresh
  frame on almost every policy step and leaves exposure headroom.
- **The effective visual rate** is the minimum of the camera fps and the rate at which the encoder can run on the deploy computer.
  - The encoder runs once per new frame and its latent is cached, so the GRU always steps at 50 Hz.
  - In sim, the frame rate is modelled inside the depth observation term. Sensors update on the 50 Hz render step, so
    `update_period` = 1/30 s would really give 25 Hz.
- **Latency is the bigger factor.** We have no measurement yet. The `ZiwenZhuang/parkour` Go2 config trains with
  80 to 142 ms and a 10 Hz refresh, so the default training range is **40 to 140 ms** until ours is measured.
  - **Hardware measurement:** compare the frame metadata timestamps (sensor timestamp vs arrival) with the policy-step
    clock, and log the distribution of frame ages.
  - **Sim model:** per-env depth latency randomised over the measured range, in policy steps, with the existing
    `DelayedJointPositionAction` ring-buffer pattern. The camera fps is also a profile parameter, so training can randomise over
    {30, 60} fps if the deploy computer turns out slower.

### 4. Training plan (stairs out of scope)
All phases use the iter4 architecture block in the profile, the same block as `iter5_gait_yaw.yaml`: history 1, `command_dim` 5,
pinned height 0.337, raw joint_vel noise 1.5, kp40/kd0.8.

#### A: terrain-relative rewards, stronger foot terms, flat to extreme rough
- **Terrain-relative measurements:**
  - **Base height:** base z minus the mean of a ray-cast patch under the base. The height scanner is used for the reward only,
    never as an actor observation.
  - **Foot terms:** `foot_lift_exp` and `foot_swing_clearance` use foot z minus the terrain height under each foot, from a
    one-ray `RayCaster` per foot.
  - **Implementation:** the maths goes in pure helpers in `mdp/terrain_relative.py`. A test proves each term equals today's
    formula on flat ground, so iter4 and iter5 are unaffected.
- **Stronger foot terms:**
  - raise the `foot_swing_clearance`, `foot_sliding` and `foot_lift` weights (starting from iter5's −3.0 / −3.0 / 1.0, then tuned);
  - add a **foot-stumble** penalty: horizontal contact force greater than k× vertical, Isaac Lab's standard rough-terrain term.
  - All of these are profile weights.
- **Terrain: superseded by Part 4a** (types, steps, slopes, curriculum, equal coverage replaced). The text below is the earlier stair-free design, kept for history. It used one generator (`terrain_type: generator`) and two small custom classes:
  - its random-rough terrain ignores difficulty, so we need a scaled version;
  - its generator's first row is not quite flat, so a subclass spaces the rows as `row / (num_rows - 1)`.
  - **Sub-terrains, equal proportions:**
    - `random_rough` (height-field uniform noise);
    - `discrete_obstacles` (low blocks);
    - `wave`;
    - `pyramid_slope` (gentle slopes).
  - **Difficulty:** every sub-terrain scales with its row, and **row 0 is perfectly flat for all of them**. The rows are evenly
    spaced from 0 to 1.
  - **Starting maxima ("extreme"), all profile values:**
    - noise ±6 cm with 1 cm steps;
    - obstacles up to 10 cm;
    - wave amplitude up to 10 cm;
    - slopes up to 0.3 rad.
  - **Equal coverage:** the generator builds its ordered grid (`curriculum=True`) while the `terrain_levels` term is off and
    `max_init_terrain_level=None`. Envs then spawn uniformly over every row and column, so flat and extreme are equally
    represented, as required.
  - **Optional curriculum:** a profile switch, `terrain_sampling: uniform|curriculum`, can instead turn on `terrain_levels_vel`
    if uniform spawning stalls early learning.
- **Network:** unchanged (47/50), so A starts from iter4 through the profile's `warm_start` key, with `difficulty_scale: 1.0`. iter4's saved terrain
  levels are not restored.
- **Gates:**
  - flat-ground tracking within 5% of iter4 (`run_sim2sim_eval.sh --profile`);
  - success and tracking per difficulty bin recorded with `eval_terrain.py` (§6). This is the **blind baseline**.

#### B: privileged critic with a terrain map (built 2026-12-18, not yet trained)
- **Critic inputs:** the critic's own 306 (6-frame stack) plus a separate observation group `terrain` (195 values, never read by the actor):
  - a **yaw-aligned local heightmap**, 17 x 11 points, 1.6 x 1.0 m at 0.1 m, from the terrain table (`mdp/terrain_reference.py`), not a ray-caster; value = `(ground + 0.337 - base height)`
    clipped to +-1 m, times 5 (0 = ground where a normal stance expects it; a 10 cm step reads 0.5). No observation normaliser is active in any saved model, so the scale matters;
  - 4 foot contact flags (force over 1 N) and 4 foot clearances (sole height above the highest ground within 7 cm, clipped to +-0.5 m, times 5).
- **Switch:** one profile line, `agent.obs_groups.critic: [critic, terrain]`. Without it the critic stays blind, which is Train A, so A and B differ by that line only.
  The critic's groups must be the same in every phase (`train_profile.py`), and `check_profile.py` sums them.
- **Encoder:** the 187 points go straight into the critic MLP (what legged_gym and Isaac Lab do); a small CNN (`critic_terrain_encoder: cnn`) is added only if B's value loss
  does not beat A's. Changed from the earlier plan (CNN first).
- **Play and evaluation** load the actor only when the checkpoint's critic is wider than the environment's (`policy_interface.load_actor_only`); a wrong actor width is still an error.
- **See it:** `env.observations.terrain.heightmap.params.show_markers=True` in play draws robot 0's points (blue lower, green level, red higher).
- **Warm start (later):** iter4/A critic weights go into the proprio columns, the new columns start at zero, and the actor is untouched.
- **Teacher variant (later):** the same config with `actor_privileged: true` adds the heightmap to the **actor** too, initialised from zero-padded columns. It is trained only if the gate in C fires, serves as the teacher for distillation and never goes to hardware.
- **Gate:** at least as good as A on rough bins, and value loss converges faster (paired runs, same seed and length).

#### C: actor sees depth
- **Model:** the depth encoder + GRU + iter4 MLP from §5, warm-started from B, with the critic from B.
- **Two phases in one profile:**
  1. `freeze_backbone: true` for about 300 iterations, so only the encoder, GRU and the new first-layer columns learn;
  2. joint training at lr 3e-4.
- **Depth randomisation in the observation term,** ramped by `difficulty_scale`:
  - noise that grows as z²;
  - pixel dropout and rectangular holes;
  - dropout at depth edges;
  - latency and fps (§3);
  - extrinsics jitter.
- **Ablations, all profile switches:** `memory: none` (feed-forward, K=3 frames) vs `gru`, and depth zeroed.
- **Gates:**
  - beats B's blind actor on the rough bins;
  - zeroing depth hurts, which proves the depth is used;
  - the stress condition stays within 10 percentage points of clean.
- **Fallback, fixed now:** if C runs at less than 1/4 of B's throughput, or misses its gate after 3000 iterations, train the B
  teacher and distil it into the depth+GRU student, then fine-tune with PPO. RSL-RL 3.1.2's `StudentTeacherRecurrent` accepts only
  1D observations, so this needs a custom student class.

### 5. D: network configuration
```
actor (deployable):
  proprio 47 (iter4 layout, raw) ───────────────────────────────────────────────────┐
  depth → encoder (small_cnn | defm_*) → Linear → 128 → GRU(128→64) → z (64) ──────┴→ [47 | 64] → iter4 MLP 256-512-128 → 12
critic (training only):
  proprio 50 + contacts 4 + clearances 4 ──────────────────────────────┐
  heightmap 17×11 → CNN → 32 ──────────────────────────────────────────┴→ iter4 critic MLP (first layer expanded) → V
```
- **Pretrained encoders (surveyed 2026-12-14):**
  - **DeFM** (ETH RSL, arXiv 2601.18923, accepted to T-RO; Apache-2.0; `pip install defm` or
    `torch.hub leggedrobotics/defm:main`; weights on Hugging Face `leggedrobotics/defm`):
    - Self-supervised on 60M **depth** images.
    - 12 variants; the small distilled CNNs are EfficientNet-B0 (3.0M), RegNetY-400MF (4.1M) and ResNet-18 (11.7M).
    - Jetson Orin, PyTorch, 224×224, batch 1: 21 ms, 25 ms and 8.7 ms respectively. That is without TensorRT, which would be
      faster.
    - Input is metric depth through their `preprocess_depth_image` helper (3-channel log encoding; H and W multiples of 32).
    - Output is a pooled global feature plus a stride-16 feature map.
    - Frozen DeFM came within 0.3 percentage points of a CNN trained from scratch on ANYmal ladder climbing.
    - **Best candidate.**
  - **MGDP** (arclab-hku): no released checkpoints, no license file, Isaac Gym only. **Not usable.**
  - **Extreme Parkour / egocentric-vision works:** Isaac Gym / legged_gym, encoders trained per robot inside the policy. There is
    no standalone depth encoder to reuse.
  - **ImageNet ResNet-18 with the first conv averaged to 1 channel:** a baseline only.
- **Encoder options,** set by profile `agent.policy.encoder`:
  - **`small_cnn`:** the 3-conv `DepthEncoder` from `feature/stairs`, input 1×60×106, trained from scratch. The default and the
    cheapest.
  - **`defm_resnet18` / `defm_effnet_b0`:**
    - **Frozen backbone:** at 128×224 (multiples of 32), with only the projection trained. Weights are downloaded once into
      `src/env/quadruped_go2_locomotion/resources/pretrained/`, git-ignored, with a fetch script like `fetch_go2_model.sh`.
    - **Features precomputed:** because the backbone is frozen, its features are computed inside the observation term under
      `no_grad`. The rollout buffer then stores features, not images, so memory stays small (images at 224 px for 1024 envs
      would take about 7 GB in float32).
    - **Fine-tuning** the backbone is a later option, behind a profile flag.
  - **Decision rule,** fixed before any results:
    - Pick DeFM only if it beats `small_cnn` on the C rough-bin success (stress condition) by at least 5 percentage points,
      beyond the seed spread.
    - It must also meet the deploy latency budget once the computer is chosen.
    - Otherwise keep `small_cnn`.
- **Fusion and iter4 reuse (`PerceptiveActorCritic`,** `src/env/quadruped_go2_locomotion/modules/perceptive_actor_critic.py`):
  - The actor MLP layers 2, 4 and 6 and `log_std` are copied from the iter4/B checkpoint.
  - `actor.0.weight` goes from 256×47 to 256×111: the 47 columns are copied, the 64 new ones are zero, and the bias is copied.
  - At iteration 0 the output equals iter4's to 1e-6.
  - The critic is treated the same way.
  - The warm start asserts that the proprio width is 47.
- **Recurrence on RSL-RL 3.1.2,** which has no CNN modules but does have recurrent PPO plumbing:
  - The module sets `is_recurrent=True` and implements `act(obs, masks, hidden_state)`, `evaluate(...)`, `get_hidden_states()`
    and `reset(dones)`.
  - It uses `rsl_rl.networks.memory.Memory(type="gru")` on the visual latent only.
  - The critic is not recurrent, but RSL-RL's storage crashes on a `None` critic state. The module returns a dummy one, and
    `(None, None)` before the first step.
  - In recurrent minibatches the proprio inputs are un-padded with the same masks as the GRU output, and the padded 5D depth is
    flattened before the encoder.
- **Settings:**
  - observation normalisation stays off (iter4 trained raw);
  - depth is normalised in the term (near 0.28 m, far 2.0 m, invalid = far);
  - all sizes (latent, GRU hidden, depth resolution, K) are profile values;
  - `_check_architecture_is_constant` extends to `agent.policy.*`, except `freeze_backbone`.
- **Export:** two-input ONNX/JIT (`proprio`, `depth` or `features`), with the GRU hidden state as explicit input and output.

### 6. E: train and test with the existing suite
- **Tasks:**
  - `Quadruped-Locomotion-Go2-Rough` (A, B: terrain, no camera);
  - `Quadruped-Locomotion-Go2-Rough-Vision` (C: same plus camera; `--enable_cameras` only with the `rtx` backend);
  - each with a `-Play` variant.
  - Everything else is selected by the profile. A profile without a `perception:` block is blind.
- **Depth backends:** `raycast` (`RayCasterCamera`, terrain only, no renderer) is the training default; `rtx` (`TiledCamera`, sees the
  robot too) is for checks and play. Both must give the same image at the same pose.
- **Profiles:** `src/training/profiles/rough_a.yaml`, `rough_b_critic.yaml` and `rough_c_vision.yaml`, run with
  `train.sh --profile ...`, phases and batching exactly as today.
  - New profile key `warm_start: {checkpoint, difficulty_scale}`, checked by the loader (file exists, widths match via
    `check_profile.py`). It applies only to a fresh run, not a resume, and replaces hand-seeding run folders.
  - Derived values (camera offset, intrinsics, frame period in steps) are computed by one `finalize_cfg(env_cfg)`. It is called
    after Hydra in `train.py`, `play.py` and `profile_resolve.py`, because `__post_init__` runs before the overrides. Unit-tested:
    an override of the mount pitch must change the sensor offset.
- **Pre-flight:** `check_profile.py` is extended to cover the depth or feature shape, the policy class and the GRU size vs the
  checkpoint.
- **Evaluation:**
  - `src/play/eval_terrain.py` follows `eval_velocity_tracking.py`: fixed seed and a deterministic course of difficulty bins
    {0, 0.25, 0.5, 0.75, 1.0} × each sub-terrain. A 40 s walk crosses several tiles, so scores go to the tile under the robot.
  - Metrics: success, falls, tracking error, foot stumbles, clearance, torque.
  - Conditions: clean, training-augmented, stress, and depth zeroed.
  - Results go to a CSV in the run folder.
- **Play:** `play.py` with the depth viewer, plus the vision export branch, ported.
- **sim2sim:**
  - Keep `run_sim2sim_eval.sh --profile` for the flat non-regression.
  - Add MuJoCo depth rendering (`mujoco.Renderer` depth mode) from the same sensor file, on a height field exported from the Isaac
    terrain, so perception gets a second simulator check before hardware.
- **Deploy:**
  - `src/deploy/realsense_stream.py`: pyrealsense2 at the chosen fps; preprocessing imported from the shared `depth_math.py` in `src/common/`;
    frame timestamps logged.
  - `src/deploy/profiles/go2_rough_vision.yaml`.
  - It names the same sensor file as training. The exported `policy_manifest.yaml` records the settings the policy was trained with,
    and a mismatch is refused.
  - Fallback to the A/B blind policy if depth is stale (over 200 ms) or mostly invalid. Both use the same proprio layout.
- **Healthcheck:** pure tests in `unit`; Isaac camera and shape tests as a new `perception-isaac` case. Runs happen in the testing
  container, never in the live training container.
- **Branching and docs:**
  - Commit the current uncommitted iter5 and profile work on `development` first, push it, then branch `perceptive_locomotion` from
    `development`.
  - Port from `feature/stairs` one piece per commit, with tests.
  - This file replaces `vision_staircase_plan.md`.
  - Add a CLAUDE.md "Perception" paragraph.
  - Each curated perception model's `SUMMARY.md` records the mount, fps, encoder and warm-start parent.

### Verification
- **T1 Camera maths (pure):** the quaternion axes are correct; the URDF chain composes to (0.2203, 0, 0.1225, pitch 0.05); the
  floor fit recovers a synthetic mount.
- **T2 Terrain-relative rewards (pure):** they equal today's formulas on flat ground and differ correctly on a synthetic bump.
- **T3 Recurrent PPO plumbing (pure torch):**
  - a fake env with 4D depth through the real RSL-RL `PPO` and `RolloutStorage`;
  - hidden states reset on `dones`;
  - epoch-0 minibatch log-probs equal the rollout log-probs.
- **T4 Warm start (pure):** `PerceptiveActorCritic` loaded from iter4 equals iter4's actions to 1e-6 for every encoder and memory
  option; gradients are non-zero after one step; frozen parameters do not change.
- **T5 Isaac:**
  - the camera wall and floor test;
  - the terrain generator really gives a flat row 0 and evenly spread difficulty;
  - obs shapes for both tasks;
  - every new profile resolves through Hydra.
- **T6 Export:** JIT and ONNX equal the in-memory policy over a 50-step sequence, hidden state included.
- **T7 Smoke runs:** 50 iterations each for A, B and C. At iteration 0 the flat-bin reward is near iter4's.
- **T8 Hardware, before C training:**
  - `rs-enumerate-devices` confirms the modes;
  - the frame-age distribution is measured at the chosen fps;
  - calibration agrees with a tape measurement to ±1 cm / ±1°.
- **Commits** only after tests pass (CLAUDE.md).

### References
- Community Go2 + RealSense URDF: https://github.com/abizovnuralem/go2_ros2_sdk/blob/master/go2_robot_sdk/urdf/go2_with_realsense.urdf
- DeFM: https://de-fm.github.io, https://huggingface.co/leggedrobotics/defm, arXiv 2601.18923
- MGDP: https://arclab-hku.github.io/MGDP, https://github.com/arclab-hku/MGDP
- Extreme Parkour: https://github.com/chengxuxin/extreme-parkour
- Legged Locomotion in Challenging Terrains using Egocentric Vision: https://arxiv.org/abs/2211.07638
- Intel RealSense D435 specifications: https://www.intel.com/content/www/us/en/products/sku/128255/intel-realsense-depth-camera-d435/specifications.html
- RealSense D400 series datasheet (image formats table): https://www.mouser.com/pdfdocs/Intel_D400_Series_Datasheet.pdf
- RSL-RL: https://github.com/leggedrobotics/rsl_rl
