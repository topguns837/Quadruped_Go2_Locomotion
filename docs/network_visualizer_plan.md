# Network visualiser plan (planned 2026-12-18, not built yet)
**Goal:** one window showing the network drawn as a diagram, how its gradients move during training, and which inputs the policy actually uses.
Today only reward and loss curves exist (TensorBoard events read by `src/common/live_dashboard.py`). TensorBoard 2.21, wandb 0.30 and onnx are
in the container, but none gives the wiring, gradient flow and input usage together, and `torchview`/`captum` are not installed. So we build a
small probe plus a viewer rather than adopt a tool.

**Two pieces**
1. **Probe** (`src/training/network_probe.py`, hooked in `src/training/train.py`; off by default, `--probe_every N`, profile key `probe: {every: 25}`):
   read-only, never changes a loss or weight. Every N iterations it writes a snapshot to `<run>/probe/`: `probe.jsonl` (small numbers, appended)
   and `probe_latest.npz` (arrays). Per snapshot:
   - per Linear layer of actor and critic: gradient norm before clipping (a `register_post_accumulate_grad_hook` on each parameter, armed only on
     probe iterations; `PPO.update` calls `loss.backward()`, `clip_grad_norm_`, `optimizer.step()`), weight norm, update ratio `|dw|/|w|`,
     fraction of dead units on a batch (forward hooks);
   - total gradient norm and how often clipping fired;
   - **input usage:** per input feature, the root of the summed squared Jacobian of the actor's mean action with respect to that input, averaged
     over 256 observations taken from the rollout storage (`runner.alg.storage`); also the first-layer column norm per input (needs no data);
   - the input layout: names, start, width and history per group, taken from `src/play/policy_interface.py`'s `_TERMS` table so it always
     matches the real observation layout (term-major, newest last, 6 frames today). A depth branch is just another group later.
2. **Viewer** (`src/common/network_viewer.py`, host matplotlib, same launch pattern and `--output PNG` headless mode as `live_dashboard.py`):
   - left: the network diagram. Input groups as boxes sized by width, then each layer, then the 12 outputs; layer colour = gradient norm (log scale);
     edge thickness from the first layer = mean |weight| of that group; actor/critic switch;
   - top right: per-layer gradient norms and update ratios over iterations (log y), with a marker where clipping fired and a warning for vanishing
     or exploding values;
   - bottom right: input usage as a bar per group (share of total) and a heatmap per feature (history frame by term), plus the share of each group over iterations;
   - an iteration slider; "live" follows the newest snapshot.

**Later (not in the first version):** replay of a finished run from saved checkpoints (needs a stored observation batch, `probe_obs.pt`, at run start);
a depth saliency panel and the depth-blanking ablation score once the depth network exists (Step 8); wandb logging as an option.

**Tests first**
- Host, torch (container): a tiny MLP where only input 0 matters gives share ~1 for it; the gradient-norm hook equals a manual `loss.backward()` norm;
  group layout from the term table equals the real obs widths (288 and 47); snapshot file round trip; training with the probe on gives bit-identical
  weights to probe off on a tiny actor-critic.
- Viewer: renders a PNG headless from synthetic probe data, and from a snapshot with missing fields, without error.
- Isaac: a 20-iteration run with `--probe_every 5` writes snapshots with the right shapes; cost under 2% of iteration time.

**Files:** new `network_probe.py`, `network_viewer.py`, two test files; edits to `train.py`, `cli_args.py`, `train_profile.py` (the `probe:` key), the CLAUDE.md file map.
