# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The network probe (src/training/network_probe.py): torch + rsl_rl only, no simulator.

Run in the container: ``python.sh -m pytest src/training/tests/test_network_probe.py``.
"""

import importlib.util
import json
import os
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")
from rsl_rl.modules import ActorCritic  # noqa: E402
from tensordict import TensorDict  # noqa: E402

HERE = os.path.dirname(__file__)
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def load(name, *parts):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, *parts))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


probe_mod = load("network_probe", "src", "training", "network_probe.py")
acd = load("actor_critic_depth", "src", "env", "quadruped_go2_locomotion", "agents", "actor_critic_depth.py")

H, W = 12, 20  # a small image keeps the CNN tests quick
F, ACTIONS = 6, 3


def mlp_policy(seed=0):
    torch.manual_seed(seed)
    obs = TensorDict({"policy": torch.zeros(4, F), "critic": torch.zeros(4, F + 2)}, batch_size=[4])
    groups = {"policy": ["policy"], "critic": ["critic"]}
    return ActorCritic(obs, groups, ACTIONS, actor_hidden_dims=[16, 8], critic_hidden_dims=[16, 8], init_noise_std=1.0)


def depth_policy(seed=0):
    torch.manual_seed(seed)
    obs = TensorDict(
        {"policy": torch.zeros(4, F), "depth": torch.zeros(4, H * W), "critic": torch.zeros(4, F + 2)}, batch_size=[4]
    )
    groups = {"policy": ["policy", "depth"], "critic": ["critic"]}
    return acd.ActorCriticDepthRecurrent(
        obs, groups, ACTIONS, actor_hidden_dims=[16, 8], critic_hidden_dims=[16, 8], rnn_type="gru", rnn_hidden_dim=10,
        depth_h=H, depth_w=W, depth_latent=5, depth_channels=[4, 4, 4], init_noise_std=1.0,
    )


def mlp_obs(n=8):
    return TensorDict({"policy": torch.randn(n, F), "critic": torch.randn(n, F + 2)}, batch_size=[n])


def depth_obs(n=8):
    return TensorDict(
        {"policy": torch.randn(n, F), "depth": torch.rand(n, H * W) * 2, "critic": torch.randn(n, F + 2)}, batch_size=[n]
    )


MLP_LAYOUT = probe_mod.layout_from_dims(
    {"policy": [("ang_vel", F // 2), ("gravity", F // 2)], "critic": [("all", F + 2)]}, {"policy": 1, "critic": 1}
)
DEPTH_LAYOUT = probe_mod.layout_from_dims(
    {"policy": [("ang_vel", F)], "depth": [("depth", H * W)], "critic": [("all", F + 2)]},
    {"policy": 1, "depth": 1, "critic": 1}, images={"depth": (H, W)},
)


class FakeAlg:
    """The part of PPO the probe touches: .policy, .optimizer, .max_grad_norm, .storage and an update() that does
    zero_grad, backward, clip_grad_norm_, step per minibatch (as ppo.py does)."""

    def __init__(self, policy, obs, minibatches=3, max_grad_norm=1.0, storage=None):
        self.policy, self.obs, self.minibatches, self.max_grad_norm = policy, obs, minibatches, max_grad_norm
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=1e-2)
        self.storage = storage
        self.manual_norms = []

    def update(self):
        for _ in range(self.minibatches):
            self.optimizer.zero_grad()
            self.policy.reset()  # a fresh hidden state per minibatch (PPO passes the stored ones instead)
            self.policy.act(self.obs)
            loss = self.policy.action_mean.pow(2).mean() + self.policy.evaluate(self.obs).pow(2).mean()
            loss.backward()
            self.manual_norms.append({n: p.grad.norm().item() for n, p in self.policy.named_parameters() if p.grad is not None})
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
        return {}


def make_runner(alg, tmp_path, writer=None):
    return types.SimpleNamespace(alg=alg, current_learning_iteration=0, writer=writer, log_dir=str(tmp_path))


class Writer:
    def __init__(self):
        self.scalars, self.histograms = {}, {}

    def add_scalar(self, tag, value, step):
        self.scalars.setdefault(tag, []).append((step, value))

    def add_histogram(self, tag, values, step):
        self.histograms.setdefault(tag, []).append((step, tuple(values.shape)))


def storage_for(obs, hidden=None, T=4):
    n = obs.batch_size[0]
    stacked = TensorDict({k: v.unsqueeze(0).repeat(T, *([1] * v.dim())) for k, v in obs.items()}, batch_size=[T, n])
    return types.SimpleNamespace(observations=stacked, saved_hidden_state_a=hidden, saved_hidden_state_c=None)


# --------------------------------------------------------------------------------------------- layers and layout


class TestLayers:
    def test_mlp_policy_lists_actor_and_critic_linears(self):
        layers = {la.name: la for la in probe_mod.discover_layers(mlp_policy())}
        assert {"actor.0", "actor.2", "actor.4", "critic.0", "critic.2", "critic.4"} <= set(layers)
        assert layers["actor.0"].kind == "linear" and layers["actor.0"].group == "actor"
        assert layers["actor.0"].in_features == F and layers["actor.4"].out_features == ACTIONS

    def test_depth_policy_lists_the_cnn_the_gru_and_the_head(self):
        layers = {la.name: la for la in probe_mod.discover_layers(depth_policy())}
        assert layers["depth_encoder.conv.0"].kind == "conv" and layers["depth_encoder.conv.0"].group == "depth_encoder"
        assert layers["memory_a.rnn"].kind == "rnn" and layers["memory_a.rnn"].group == "memory_a"
        assert layers["memory_c.rnn"].kind == "rnn"
        assert layers["depth_encoder.head.1"].kind == "linear"

    def test_layout_is_term_major_with_starts_and_widths(self):
        lay = probe_mod.layout_from_dims({"policy": [("a", 12), ("b", 18)]}, {"policy": 6})
        terms = lay["policy"]["terms"]
        assert lay["policy"]["width"] == 30
        assert [(t["name"], t["start"], t["width"], t["history"]) for t in terms] == [("a", 0, 12, 6), ("b", 12, 18, 6)]

    def test_layout_keeps_the_image_shape(self):
        assert DEPTH_LAYOUT["depth"]["image"] == [H, W]


# --------------------------------------------------------------------------------------------- input usage


class TestInputUsage:
    def test_only_the_input_the_network_uses_has_usage(self):
        policy = mlp_policy()
        with torch.no_grad():
            first = policy.actor[0].weight
            keep = first[:, 0].clone()
            first.zero_()
            first[:, 0] = keep
        usage = probe_mod.input_usage(policy, mlp_obs(32), None, MLP_LAYOUT)
        feat = usage["features"]["policy"]
        assert feat.shape == (F,) and feat[0] > 0 and np.allclose(feat[1:], 0.0, atol=1e-7)
        assert usage["share"]["policy"] == pytest.approx(1.0)

    def test_the_depth_group_sums_its_pixels_into_one_share(self):
        usage = probe_mod.input_usage(depth_policy(), depth_obs(16), None, DEPTH_LAYOUT)
        assert usage["features"]["depth"].shape == (H * W,) and usage["features"]["policy"].shape == (F,)
        assert sum(usage["share"].values()) == pytest.approx(1.0)
        assert usage["share"]["depth"] > 0

    def test_recurrent_usage_accepts_a_stored_hidden_state_and_leaves_the_live_one_alone(self):
        policy = depth_policy()
        policy.act(depth_obs(8))
        live = policy.memory_a.hidden_state.clone()
        hidden = torch.randn(1, 16, 10)
        usage = probe_mod.input_usage(policy, depth_obs(16), hidden, DEPTH_LAYOUT)
        assert np.isfinite(usage["features"]["policy"]).all()
        assert torch.equal(policy.memory_a.hidden_state, live)

    def test_dead_units_are_reported_per_layer(self):
        usage = probe_mod.input_usage(mlp_policy(), mlp_obs(32), None, MLP_LAYOUT)
        assert 0.0 <= usage["dead"]["actor.0"] <= 1.0 and "actor.4" not in usage["dead"]  # the output layer has no activation

    def test_sampled_hidden_states_have_the_layout_the_gru_expects(self):
        T, N, layers, hdim = 4, 6, 1, 10
        saved = [torch.arange(T * layers * N * hdim, dtype=torch.float32).reshape(T, layers, N, hdim)]
        ts, ns = torch.tensor([1, 3]), torch.tensor([2, 5])
        got = probe_mod.sample_hidden(saved, ts, ns)
        assert got.shape == (layers, 2, hdim)
        assert torch.equal(got[:, 0], saved[0][1, :, 2]) and torch.equal(got[:, 1], saved[0][3, :, 5])


# --------------------------------------------------------------------------------------------- gradients while training


def run_updates(policy_fn, obs_fn, tmp_path, probe_on, every=1, n=3, writer=None, **alg_kw):
    torch.manual_seed(123)
    policy = policy_fn()
    obs = obs_fn()
    alg = FakeAlg(policy, obs, storage=storage_for(obs), **alg_kw)
    runner = make_runner(alg, tmp_path, writer)
    probe = None
    if probe_on:
        layout = DEPTH_LAYOUT if "depth" in obs.keys() else MLP_LAYOUT
        probe = probe_mod.NetworkProbe(runner, layout, os.path.join(str(tmp_path), "probe"), every=every, samples=16)
        probe.attach()
    for i in range(n):
        runner.current_learning_iteration = i - 1 if i else 0
        runner.alg.update()
    return policy, alg, probe


class TestTraining:
    @pytest.mark.parametrize("policy_fn,obs_fn", [(mlp_policy, mlp_obs), (depth_policy, depth_obs)], ids=["mlp", "depth"])
    def test_probe_on_gives_bit_identical_weights_to_probe_off(self, tmp_path, policy_fn, obs_fn):
        torch.manual_seed(5)
        off, _, _ = run_updates(policy_fn, obs_fn, tmp_path / "off", False)
        torch.manual_seed(5)
        on, _, _ = run_updates(policy_fn, obs_fn, tmp_path / "on", True)
        for (k, a), (_, b) in zip(off.state_dict().items(), on.state_dict().items()):
            assert torch.equal(a, b), k

    def test_gradient_norms_equal_a_manual_backward(self, tmp_path):
        _, alg, probe = run_updates(mlp_policy, mlp_obs, tmp_path, True, n=1)
        record = probe.last_record
        manual = np.mean([m["actor.0.weight"] ** 2 + m["actor.0.bias"] ** 2 for m in alg.manual_norms], axis=0)
        assert record["grad_norm"]["actor.0"] == pytest.approx(float(np.mean(
            [np.sqrt(m["actor.0.weight"] ** 2 + m["actor.0.bias"] ** 2) for m in alg.manual_norms])), rel=1e-5)
        assert manual > 0

    def test_clip_rate_counts_minibatches_over_the_limit(self, tmp_path):
        _, _, tight = run_updates(mlp_policy, mlp_obs, tmp_path / "t", True, n=1, max_grad_norm=1e-9)
        _, _, loose = run_updates(mlp_policy, mlp_obs, tmp_path / "l", True, n=1, max_grad_norm=1e9)
        assert tight.last_record["clip_rate"] == 1.0 and loose.last_record["clip_rate"] == 0.0

    def test_update_ratio_is_the_relative_weight_change(self, tmp_path):
        policy_fn = mlp_policy
        torch.manual_seed(123)
        ref = policy_fn()
        before = ref.actor[0].weight.detach().clone()
        _, alg, probe = run_updates(policy_fn, mlp_obs, tmp_path, True, n=1)
        after = alg.policy.actor[0].weight.detach()
        w_before = torch.cat([before.flatten(), ref.actor[0].bias.detach().flatten()])
        w_after = torch.cat([after.flatten(), alg.policy.actor[0].bias.detach().flatten()])
        expected = ((w_after - w_before).norm() / w_before.norm()).item()
        assert probe.last_record["update_ratio"]["actor.0"] == pytest.approx(expected, rel=1e-4)

    def test_only_every_nth_iteration_is_probed(self, tmp_path):
        _, _, probe = run_updates(mlp_policy, mlp_obs, tmp_path, True, every=2, n=5)
        lines = open(os.path.join(str(tmp_path), "probe", "probe.jsonl")).read().splitlines()
        assert [json.loads(x)["iter"] for x in lines] == [0, 2, 4]

    def test_a_failure_disables_the_probe_without_stopping_training(self, tmp_path, capsys):
        policy, alg, probe = run_updates(mlp_policy, mlp_obs, tmp_path, True, n=1)
        probe.input_usage_fn = lambda *a, **k: 1 / 0
        runner_iter = probe.runner.current_learning_iteration = 5
        probe.runner.alg.update()  # must not raise
        assert probe.disabled and "disabled" in capsys.readouterr().out and runner_iter == 5


# --------------------------------------------------------------------------------------------- outputs


class TestOutputs:
    def test_tensorboard_tags_and_histograms_are_written(self, tmp_path):
        writer = Writer()
        run_updates(depth_policy, depth_obs, tmp_path, True, n=1, writer=writer)
        tags = set(writer.scalars)
        assert {"Probe/grad_norm/actor.0", "Probe/grad_norm/memory_a.rnn", "Probe/grad_norm/depth_encoder.conv.0"} <= tags
        assert {"Probe/update_ratio/actor.0", "Probe/clip_rate", "Probe/total_grad_norm"} <= tags
        assert {"Probe/usage/depth", "Probe/usage/policy", "Probe/dead/actor.0"} <= tags
        assert "Probe/weights/actor.0" in writer.histograms and "Probe/grads/actor.0" in writer.histograms

    def test_snapshot_files_round_trip(self, tmp_path):
        _, _, probe = run_updates(depth_policy, depth_obs, tmp_path, True, n=1)
        out = os.path.join(str(tmp_path), "probe")
        meta = json.load(open(os.path.join(out, "probe_meta.json")))
        assert meta["layout"]["depth"]["image"] == [H, W]
        assert {la["name"] for la in meta["layers"]} >= {"actor.0", "depth_encoder.conv.0", "memory_a.rnn"}
        record = json.loads(open(os.path.join(out, "probe.jsonl")).read().splitlines()[-1])
        assert record["iter"] == 0 and set(record["usage_share"]) == {"policy", "depth"}
        arrays = np.load(os.path.join(out, "probe_latest.npz"))
        assert arrays["usage/depth"].shape == (H * W,) and arrays["usage/policy"].shape == (F,)
        assert arrays["column_norm/policy"].shape == (F,) and arrays["column_norm/depth"].shape == (H * W,)

    def test_a_weight_sample_of_every_linear_layer_is_saved_for_the_neuron_view(self, tmp_path):
        _, alg, _ = run_updates(mlp_policy, mlp_obs, tmp_path, True, n=1)
        out = os.path.join(str(tmp_path), "probe")
        meta = json.load(open(os.path.join(out, "probe_meta.json")))
        arrays = np.load(os.path.join(out, "probe_latest.npz"))
        info = {la["name"]: la for la in meta["layers"]}
        assert info["actor.0"]["sample_out"] == list(range(16)) and info["actor.0"]["sample_in"] == list(range(F))
        sample = arrays["sample/actor.0"]
        weight = alg.policy.actor[0].weight.detach().numpy()
        assert sample.shape == (16, F) and np.allclose(sample, weight[np.ix_(info["actor.0"]["sample_out"], info["actor.0"]["sample_in"])])

    def test_conv_and_rnn_layers_get_unit_by_unit_samples_too(self, tmp_path):
        _, alg, _ = run_updates(depth_policy, depth_obs, tmp_path, True, n=1)
        out = os.path.join(str(tmp_path), "probe")
        meta = json.load(open(os.path.join(out, "probe_meta.json")))
        arrays = np.load(os.path.join(out, "probe_latest.npz"))
        policy = alg.policy
        info = {la["name"]: la for la in meta["layers"]}
        convs = [la for la in meta["layers"] if la["kind"] == "conv"]
        assert convs and all(f"sample/{la['name']}" in arrays.files for la in convs)
        first = convs[0]
        kernel = dict(policy.named_modules())[first["name"]].weight.detach()  # (out, in, kh, kw)
        sample = arrays[f"sample/{first['name']}"]
        assert sample.shape == (len(info[first["name"]]["sample_out"]), len(info[first["name"]]["sample_in"]))
        o, i = info[first["name"]]["sample_out"][1], info[first["name"]]["sample_in"][0]
        expected = float(kernel[o, i].norm()) * np.sign(float(kernel[o, i].sum()))  # strength of one channel -> channel link
        assert np.isclose(sample[1, 0], expected, rtol=1e-4)
        # the head Linear after the CNN is summarised per conv CHANNEL (its columns are channel x pixels)
        head = next(la for la in meta["layers"] if la["name"].startswith("depth_encoder.head") and la["kind"] == "linear")
        assert arrays[f"sample/{head['name']}"].shape[1] == len(info[convs[-1]["name"]]["sample_out"])
        # the GRU's samples cover only the columns that come from the encoder (proprio columns come first)
        rnn = info["memory_a.rnn"]
        assert arrays["sample/memory_a.rnn"].shape == (len(rnn["sample_out"]), len(info[head["name"]]["sample_out"]))

    def test_the_sample_is_evenly_spaced_and_capped(self):
        idx = probe_mod.sample_indices(288, 24)
        assert len(idx) == 24 and idx[0] == 0 and idx[-1] == 287 and idx == sorted(set(idx))
        assert probe_mod.sample_indices(5, 24) == [0, 1, 2, 3, 4]

    def test_onnx_files_for_netron_load_for_both_networks(self, tmp_path):
        onnx = pytest.importorskip("onnx")
        run_updates(depth_policy, depth_obs, tmp_path, True, n=1)
        out = os.path.join(str(tmp_path), "probe")
        for name in ("actor.onnx", "critic.onnx"):
            onnx.checker.check_model(onnx.load(os.path.join(out, name)))
        ops = {n.op_type for n in onnx.load(os.path.join(out, "actor.onnx")).graph.node}
        assert "Conv" in ops and "GRU" in ops  # the CNN and the memory are in the drawing

    def test_the_probe_leaves_the_writer_alone_when_there_is_none(self, tmp_path):
        run_updates(mlp_policy, mlp_obs, tmp_path, True, n=1, writer=None)


# --------------------------------------------------------------------------------------------- ActorCriticPerceptive


def perceptive_policy(seed=0, encoder="small_cnn"):
    torch.manual_seed(seed)
    depth_width = H * W if encoder == "small_cnn" else 7
    obs = TensorDict(
        {"policy": torch.zeros(4, F), "depth": torch.zeros(4, depth_width), "critic": torch.zeros(4, F + 2)}, batch_size=[4]
    )
    groups = {"policy": ["policy", "depth"], "critic": ["critic"]}
    return acd.ActorCriticPerceptive(
        obs, groups, ACTIONS, actor_hidden_dims=[16, 8], critic_hidden_dims=[16, 8], rnn_type="gru", rnn_hidden_dim=10,
        depth_h=H, depth_w=W, depth_latent=5, depth_channels=[4, 4, 4], visual_proj_dim=9, encoder=encoder, init_noise_std=1.0,
    )


class TestPerceptive:
    def test_layers_include_visual_proj_and_no_critic_memory(self):
        layers = {la.name: la for la in probe_mod.discover_layers(perceptive_policy())}
        assert layers["visual_proj.0"].group == "visual_proj" and layers["visual_proj.0"].out_features == 9
        assert layers["memory_a.rnn"].in_features == 9  # the GRU sees only the picture feature
        assert layers["actor.0"].in_features == F + 10  # proprio + GRU hidden
        assert not any(la.group == "memory_c" for la in layers.values())

    def test_gru_samples_come_from_the_visual_projection_not_the_encoder(self):
        policy = perceptive_policy()
        layers = probe_mod.discover_layers(policy)
        meta = {m["name"]: m for m in probe_mod.layer_meta(layers)}
        assert meta["memory_a.rnn"]["sample_in"] == list(range(9))  # every GRU input comes from a drawn stage
        samples = probe_mod.weight_samples(policy, layers)
        assert samples["sample/memory_a.rnn"].shape == (10, 9)

    def test_actor_mean_matches_act_inference(self):
        policy, obs = perceptive_policy(), depth_obs()
        policy.reset()
        expected = policy.act_inference(obs)
        policy.reset()
        got = probe_mod.actor_mean(policy, obs)
        assert torch.allclose(got, expected, atol=1e-6)

    def test_critic_value_matches_evaluate(self):
        policy, obs = perceptive_policy(), depth_obs()
        assert torch.allclose(probe_mod.critic_value(policy, obs), policy.evaluate(obs), atol=1e-6)

    def test_input_usage_and_column_norms_cover_proprio_and_picture(self):
        policy, obs = perceptive_policy(), depth_obs()
        out = probe_mod.input_usage(policy, obs, None, DEPTH_LAYOUT)
        assert set(out["share"]) == {"policy", "depth"} and abs(sum(out["share"].values()) - 1.0) < 1e-5
        assert out["share"]["depth"] > 0  # the picture reaches the action through the GRU
        cols = probe_mod.column_norms(policy, {**DEPTH_LAYOUT, "policy": {"width": F}})
        assert cols["policy"].shape == (F,) and np.isfinite(cols["policy"]).all()
        assert np.isnan(cols["depth"]).all()

    def test_features_mode_runs(self):
        policy = perceptive_policy(encoder="features")
        layers = probe_mod.discover_layers(policy)
        assert not any(la.group == "depth_encoder" for la in layers)
        obs = TensorDict({"policy": torch.randn(8, F), "depth": torch.randn(8, 7), "critic": torch.randn(8, F + 2)}, batch_size=[8])
        assert probe_mod.actor_mean(policy, obs).shape == (8, ACTIONS)

    def test_probe_on_gives_bit_identical_weights_to_probe_off(self, tmp_path):
        torch.manual_seed(5)
        off, _, _ = run_updates(perceptive_policy, depth_obs, tmp_path / "off", False)
        torch.manual_seed(5)
        on, _, probe = run_updates(perceptive_policy, depth_obs, tmp_path / "on", True)
        for (k, a), (_, b) in zip(off.state_dict().items(), on.state_dict().items()):
            assert torch.equal(a, b), k
        assert not probe.disabled and probe.last_record["grad_norm"]["visual_proj.0"] > 0

    def test_onnx_has_the_cnn_the_gru_and_the_proprio_skip(self, tmp_path):
        onnx = pytest.importorskip("onnx")
        run_updates(perceptive_policy, depth_obs, tmp_path, True, n=1)
        out = os.path.join(str(tmp_path), "probe")
        for name in ("actor.onnx", "critic.onnx"):
            onnx.checker.check_model(onnx.load(os.path.join(out, name)))
        ops = {n.op_type for n in onnx.load(os.path.join(out, "actor.onnx")).graph.node}
        assert "Conv" in ops and "GRU" in ops
        ops_critic = {n.op_type for n in onnx.load(os.path.join(out, "critic.onnx")).graph.node}
        assert "GRU" not in ops_critic  # the critic is a plain MLP
