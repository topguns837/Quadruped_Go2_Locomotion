# Network visualiser (planned 2026-12-18, built 2026-12-21)
**Goal:** one place to see the network as a diagram, how its gradients move during training, and which inputs the policy actually uses.
Before this only reward and loss curves existed (`src/common/live_dashboard.py`). Ready-made tools do the parts they are good at; a small probe
and a thin viewer cover what none of them knows about our observation layout.

| Need | Tool |
|---|---|
| Gradient / weight norms, update ratios, clip rate over iterations; weight and gradient histograms | **TensorBoard**: `tensorboard --logdir <run>`, tab `Probe/` (the probe writes into the run's existing event file) |
| Interactive wiring of the real graph (every op and shape, CNN and GRU included) | **Netron**: `netron <run>/probe/actor.onnx` (`critic.onnx` too). Viewing only, not the deploy export |
| Diagram coloured by the latest gradients, block / neuron toggle, input usage per group and per term x history frame | `src/common/network_viewer.py` |
| What the probe measures | `src/training/network_probe.py` |

## Use
```
# training: off by default. A profile turns it on (rough_a, rough_b_critic, rough_c_vision: every 25), or on the command line
bash src/training/train.sh --profile rough_a --probe_every 25
# watch (host; numpy + matplotlib only; works while training runs)
python3 src/common/network_viewer.py --logdir logs/rsl_rl/<experiment>/<run>
python3 src/common/network_viewer.py --logdir <run> --output /tmp/network.png --mode neuron --side critic   # headless, rewritten every --interval s (--once: one picture)
```
The window has a block / neuron switch, an actor / critic switch, an iteration slider and a "live" box that follows the newest snapshot.

## Viewing a network without a training run (built 2026-12-21)
```bash
# a trained model: any model_N.pt (reads params/agent.yaml next to it; no Isaac needed)
../IsaacLab/_isaac_sim/python.sh src/training/network_snapshot.py --checkpoint models/<run>/model_N.pt
# the untrained network a profile would train (real input widths from the env; needs Isaac, one process)
../IsaacLab/isaaclab.sh -p src/training/network_snapshot.py --profile rough_c_vision
```
Writes `logs/network_views/<name>/` (never under `models/`) and prints the viewer and Netron commands. The folder is marked
`static`: the viewer colours layers by weight norm and shows weight-norm and parameter-count bars and the first-layer weight
share per input group. Gradients, update ratios and input usage need observations and are shown as n/a. Structure and weights only.

The neuron view draws every layer type as dots: Linear = neurons, Conv2d = channels (edge = signed kernel norm of that
channel pair), GRU/LSTM = hidden units (edge = input weights folded over the gates; the arc `h(t-1)` marks the recurrent
link; the actor GRU's proprio inputs are drawn as a box). The linear head after the CNN is folded back to channels.
Up to 24 evenly spaced units per layer are drawn.

## What the probe records (every N iterations; never changes a loss, weight or random stream)
- Per layer (Linear, Conv2d, GRU/LSTM, found by walking the module tree, so it works for the MLP actor-critics of Train A / B and the depth CNN + GRU of Train C):
  gradient norm **before clipping** (mean over the update's minibatches), relative weight change of the update `|dw|/|w|`, share of dead units
  (pre-activation never above -4 on 256 sampled states; GRU: share of units with |h| > 0.95).
- Share of minibatch steps whose total gradient norm exceeded `max_grad_norm` (clipping fired).
- **Input usage:** sqrt(sum of (d mean action / d input)^2) per input feature over 256 states from the rollout storage (with the stored GRU hidden
  state for recurrent policies), and each group's share of the total. The depth image counts as one group; the first-layer column norm per input is saved too.
- The input layout (names, widths, history, image size) comes from the live observation manager, so new groups (`terrain`, `depth`) appear without code changes.
- Files in `<run>/probe/`: `probe_meta.json` (layers, layout, which weights are sampled), `probe.jsonl` (one line per snapshot), `probe_latest.npz`
  (usage, column norms, a fixed 24 x 24 weight sample of every Linear layer for the neuron view), `actor.onnx`, `critic.onnx`.
- Any probe error prints a warning and switches the probe off; training goes on.

## Guarantees checked by tests
Bit-identical weights with the probe on or off (MLP and CNN + GRU actor-critic); gradient norms equal a manual `backward()`; update ratio equals the weight
change; clip rate on a hand-made case; input usage is ~1 for the only input a tiny network uses; live GRU hidden state untouched; TensorBoard tags, files and
ONNX (`onnx.checker`). Viewer: PNGs for MLP and CNN + GRU metas in both diagram modes, missing fields, no snapshot yet. Smoke runs on the Rough and
Rough-Vision tasks produced snapshots with the right layout (6360-pixel depth group, 60 x 106).

## Cost (measured 2026-12-21, Rough, 2048 envs)
Iteration 3.42 s without the probe, 3.49 s on a probed iteration: ~0.07 s extra per probe, ~0.1% averaged at `every: 25` (gate was < 2%). The probe's work scales with its 256 samples, not with the number of envs.

## Not built yet
Replay of a finished run from its checkpoints (needs a stored observation batch `probe_obs.pt` at run start); pixel-level depth saliency and the
depth-blanking ablation score (once C has trained); wandb logging (needs an account or a server, so not planned).
