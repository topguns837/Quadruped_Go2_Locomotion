# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Static network views (src/training/network_snapshot.py): a checkpoint or an untrained policy, no training run.

Run in the container: ``python.sh -m pytest src/training/tests/test_network_snapshot.py``.
"""

import importlib.util
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")
yaml = pytest.importorskip("yaml")
from rsl_rl.modules import ActorCritic  # noqa: E402
from tensordict import TensorDict  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def load(name, *parts):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, *parts))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, os.path.join(REPO, "src", "training"))
probe = load("network_probe", "src", "training", "network_probe.py")
snap = load("network_snapshot", "src", "training", "network_snapshot.py")
acd = load("actor_critic_depth", "src", "env", "quadruped_go2_locomotion", "agents", "actor_critic_depth.py")
viewer = load("network_viewer", "src", "common", "network_viewer.py")

F, C, T, A, H, W, LAT = 12, 14, 9, 3, 12, 20, 5


def mlp(critic_groups=("critic",), seed=0):
    torch.manual_seed(seed)
    widths = {"critic": C} if len(critic_groups) == 1 else {"critic": C, "terrain": T}
    obs = TensorDict({"policy": torch.zeros(2, F), **{g: torch.zeros(2, w) for g, w in widths.items()}}, batch_size=[2])
    return ActorCritic(obs, {"policy": ["policy"], "critic": list(critic_groups)}, A,
                       actor_hidden_dims=[16, 8], critic_hidden_dims=[16, 8], init_noise_std=1.0)


def depth_model(seed=0):
    torch.manual_seed(seed)
    obs = TensorDict({"policy": torch.zeros(2, F), "depth": torch.zeros(2, H * W), "critic": torch.zeros(2, C),
                      "terrain": torch.zeros(2, T)}, batch_size=[2])
    return acd.ActorCriticDepthRecurrent(
        obs, {"policy": ["policy", "depth"], "critic": ["critic", "terrain"]}, A, actor_hidden_dims=[16, 8],
        critic_hidden_dims=[16, 8], rnn_type="gru", rnn_hidden_dim=10, depth_h=H, depth_w=W, depth_latent=LAT,
        depth_channels=[4, 4, 4], init_noise_std=1.0)


def save_run(tmp_path, model, agent_cfg=None, name="model_7.pt"):
    run = tmp_path / "run"
    (run / "params").mkdir(parents=True)
    if agent_cfg is not None:
        (run / "params" / "agent.yaml").write_text(yaml.safe_dump(agent_cfg))
    torch.save({"model_state_dict": model.state_dict(), "iter": 7}, run / name)
    return str(run / name)


MLP_CFG = {"obs_groups": {"policy": ["policy"], "critic": ["critic"]},
           "policy": {"class_name": "ActorCritic", "actor_hidden_dims": [16, 8], "critic_hidden_dims": [16, 8],
                      "init_noise_std": 1.0, "noise_std_type": "scalar", "activation": "elu",
                      "actor_obs_normalization": {}, "critic_obs_normalization": {}}}
DEPTH_CFG = {"obs_groups": {"policy": ["policy", "depth"], "critic": ["critic", "terrain"]},
             "policy": {"class_name": "ActorCriticDepthRecurrent", "actor_hidden_dims": [16, 8], "critic_hidden_dims": [16, 8],
                        "init_noise_std": 1.0, "noise_std_type": "scalar", "activation": "elu", "rnn_type": "gru",
                        "rnn_hidden_dim": 10, "rnn_num_layers": 1, "depth_group": "depth", "depth_h": H, "depth_w": W,
                        "depth_latent": LAT, "depth_channels": [4, 4, 4], "depth_near": 0.28, "depth_far": 2.0,
                        "actor_obs_normalization": False, "critic_obs_normalization": False}}


class TestStaticSnapshot:
    def test_writes_meta_arrays_and_onnx_but_no_training_records(self, tmp_path):
        policy = mlp()
        layout = probe.layout_from_dims({"policy": [("policy", F)], "critic": [("critic", C)]})
        snap.write_static_snapshot(policy, layout, str(tmp_path / "view"), source="test")
        out = tmp_path / "view"
        meta = json.loads((out / "probe_meta.json").read_text())
        assert meta["static"] is True and meta["source"] == "test"
        assert {la["name"] for la in meta["layers"]} >= {"actor.0", "critic.0"}
        assert all(la["n_params"] > 0 for la in meta["layers"])
        arrays = np.load(out / "probe_latest.npz")
        assert arrays["weight_norm/actor.0"].shape == () and float(arrays["weight_norm/actor.0"]) > 0
        assert arrays["column_norm/policy"].shape == (F,) and arrays["sample/actor.0"].shape == (16, F)
        assert (out / "actor.onnx").exists() and (out / "critic.onnx").exists()
        assert not (out / "probe.jsonl").exists() or (out / "probe.jsonl").read_text() == ""

    def test_the_viewer_renders_a_static_folder_in_both_modes_and_sides(self, tmp_path):
        policy = depth_model()
        layout = probe.layout_from_dims(
            {"policy": [("policy", F)], "depth": [("depth", H * W)], "critic": [("critic", C)], "terrain": [("terrain", T)]},
            images={"depth": (H, W)})
        snap.write_static_snapshot(policy, layout, str(tmp_path / "view"), source="test")
        for mode in ("block", "neuron"):
            for side in ("actor", "critic"):
                out = tmp_path / f"{mode}_{side}.png"
                viewer.render_png(str(tmp_path / "view"), str(out), mode=mode, side=side)
                assert out.read_bytes()[:4] == b"\x89PNG"


class TestFromCheckpoint:
    def test_a_blind_mlp_checkpoint_loads_with_its_real_weights(self, tmp_path):
        model = mlp(seed=3)
        path = save_run(tmp_path, model, MLP_CFG)
        policy, layout, _ = snap.load_checkpoint_policy(path)
        assert layout["policy"]["width"] == F and layout["critic"]["width"] == C
        for (k, a), (_, b) in zip(model.state_dict().items(), policy.state_dict().items()):
            assert torch.equal(a, b), k

    def test_the_depth_checkpoint_gets_the_image_group_and_a_combined_critic_group(self, tmp_path):
        model = depth_model(seed=4)
        path = save_run(tmp_path, model, DEPTH_CFG)
        policy, layout, _ = snap.load_checkpoint_policy(path)
        assert layout["depth"]["width"] == H * W and layout["depth"]["image"] == [H, W]
        assert layout["policy"]["width"] == F
        combined = [g for g in layout if "critic" in g]
        assert len(combined) == 1 and layout[combined[0]]["width"] == C + T  # the split critic | terrain is not in a checkpoint
        assert torch.equal(policy.state_dict()["depth_encoder.head.1.weight"], model.state_dict()["depth_encoder.head.1.weight"])

    def test_without_an_agent_yaml_a_plain_mlp_is_inferred_from_the_weights(self, tmp_path):
        path = save_run(tmp_path, mlp(seed=5), None)
        policy, layout, _ = snap.load_checkpoint_policy(path)
        assert [la.out_features for la in probe.discover_layers(policy) if la.group == "actor"] == [16, 8, A]
        assert layout["policy"]["width"] == F

    def test_a_depth_checkpoint_without_an_agent_yaml_is_refused_clearly(self, tmp_path):
        path = save_run(tmp_path, depth_model(), None)
        with pytest.raises(ValueError, match="agent.yaml"):
            snap.load_checkpoint_policy(path)

    def test_the_cli_writes_the_view_folder_and_prints_the_viewer_command(self, tmp_path, capsys):
        path = save_run(tmp_path, mlp(), MLP_CFG)
        out = tmp_path / "view"
        assert snap.main(["--checkpoint", path, "--out", str(out)]) == 0
        assert (out / "probe_meta.json").exists()
        assert "network_viewer.py --logdir" in capsys.readouterr().out

    def test_the_default_output_is_outside_the_curated_models_folder(self, tmp_path):
        path = save_run(tmp_path, mlp(), MLP_CFG)
        default = snap.default_out_dir(path)
        assert os.path.join("logs", "network_views") in default and f"{os.sep}models{os.sep}" not in default
