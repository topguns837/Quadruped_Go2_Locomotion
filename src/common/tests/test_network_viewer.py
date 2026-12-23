# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The network viewer (src/common/network_viewer.py), on synthetic probe data: numpy + matplotlib only, no torch."""

import importlib.util
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
PATH = os.path.join(HERE, "..", "network_viewer.py")
spec = importlib.util.spec_from_file_location("network_viewer", PATH)
nv = importlib.util.module_from_spec(spec)
sys.modules["network_viewer"] = nv
spec.loader.exec_module(nv)

H, W, F = 12, 20, 12


def layer(name, kind, group, i, o, output=False, sample=False):
    row = {"name": name, "kind": kind, "group": group, "in_features": i, "out_features": o, "is_output": output}
    if sample:
        row["sample_out"] = list(range(min(o, 6)))
        row["sample_in"] = list(range(min(i, 6)))
    return row


def mlp_meta():
    return {
        "every": 25, "max_grad_norm": 1.0,
        "layout": {
            "policy": {"width": F, "terms": [{"name": "ang_vel", "start": 0, "width": 6, "history": 2},
                                              {"name": "joint_pos", "start": 6, "width": 6, "history": 2}]},
            "critic": {"width": 14, "terms": [{"name": "all", "start": 0, "width": 14, "history": 1}]},
        },
        "obs_groups": {"policy": ["policy"], "critic": ["critic"]},
        "layers": [layer("actor.0", "linear", "actor", F, 16, sample=True), layer("actor.2", "linear", "actor", 16, 8, sample=True),
                   layer("actor.4", "linear", "actor", 8, 3, output=True, sample=True),
                   layer("critic.0", "linear", "critic", 14, 16, sample=True), layer("critic.2", "linear", "critic", 16, 1, output=True, sample=True)],
    }


def depth_meta():
    meta = mlp_meta()
    meta["layout"]["depth"] = {"width": H * W, "image": [H, W], "terms": [{"name": "depth", "start": 0, "width": H * W, "history": 1}]}
    meta["obs_groups"]["policy"] = ["policy", "depth"]
    meta["layers"] = [
        layer("depth_encoder.conv.0", "conv", "depth_encoder", 2, 4, sample=True),
        layer("depth_encoder.conv.2", "conv", "depth_encoder", 4, 8, sample=True),
        layer("depth_encoder.head.1", "linear", "depth_encoder", 64, 5, sample=True),
        layer("memory_a.rnn", "rnn", "memory_a", F + 5, 10, sample=True),
        layer("actor.0", "linear", "actor", 10, 16, sample=True), layer("actor.2", "linear", "actor", 16, 3, output=True, sample=True),
        layer("memory_c.rnn", "rnn", "memory_c", 14, 10, sample=True),
        layer("critic.0", "linear", "critic", 10, 16, sample=True), layer("critic.2", "linear", "critic", 16, 1, output=True, sample=True),
    ]
    return meta


def fix_sample_columns(meta):
    """Like the probe: the head's columns are the last conv's channels, the actor GRU's are the encoder outputs."""
    for la in meta["layers"]:
        if la["name"] == "depth_encoder.head.1":
            la["sample_in"] = list(range(6))
        if la["name"] == "memory_a.rnn":
            la["sample_in"] = list(range(5))
    return meta


def write_run(root, meta, iters=(0, 25, 50), arrays=True, drop=()):
    out = os.path.join(str(root), "probe")
    os.makedirs(out)
    json.dump(meta, open(os.path.join(out, "probe_meta.json"), "w"))
    names = [la["name"] for la in meta["layers"]]
    with open(os.path.join(out, "probe.jsonl"), "w") as f:
        for k, it in enumerate(iters):
            rec = {
                "iter": it, "grad_norm": {n: 10 ** (-1 - 0.3 * i - 0.1 * k) for i, n in enumerate(names)},
                "update_ratio": {n: 1e-3 / (i + 1) for i, n in enumerate(names)}, "dead": {n: 0.05 * i for i, n in enumerate(names)},
                "clip_rate": 0.5 if k == 1 else 0.0, "total_grad_norm": 0.7,
                "usage_share": {g: 1.0 / len(meta["obs_groups"]["policy"]) for g in meta["obs_groups"]["policy"]},
            }
            for key in drop:
                rec.pop(key, None)
            f.write(json.dumps(rec) + "\n")
    if arrays:
        rng = np.random.default_rng(0)
        data = {"iter": np.array(iters[-1])}
        for g in meta["obs_groups"]["policy"]:
            data[f"usage/{g}"] = rng.random(meta["layout"][g]["width"])
            data[f"column_norm/{g}"] = rng.random(meta["layout"][g]["width"]) if g != "depth" else np.full(H * W, np.nan)
        for la in meta["layers"]:
            if "sample_out" in la:
                data[f"sample/{la['name']}"] = rng.normal(size=(len(la["sample_out"]), len(la["sample_in"])))
        np.savez(os.path.join(out, "probe_latest.npz"), **data)
    return str(root)


class TestStages:
    def test_mlp_actor_runs_inputs_then_linears_then_actions(self):
        stages = nv.side_stages(mlp_meta(), "actor")
        assert [s["kind"] for s in stages] == ["input", "linear", "linear", "linear", "output"]
        assert [s.get("layer") for s in stages if s["kind"] == "linear"] == ["actor.0", "actor.2", "actor.4"]

    def test_depth_actor_has_the_cnn_the_gru_and_the_head_in_order(self):
        stages = nv.side_stages(depth_meta(), "actor")
        kinds = [(s["kind"], s.get("layer")) for s in stages]
        assert kinds[:2] == [("input", None), ("input", None)]  # proprio and the depth image
        layers = [name for _, name in kinds if name]
        assert layers == ["depth_encoder.conv.0", "depth_encoder.conv.2", "depth_encoder.head.1", "memory_a.rnn", "actor.0", "actor.2"]

    def test_critic_side_has_its_own_layers_only(self):
        layers = [s["layer"] for s in nv.side_stages(depth_meta(), "critic") if s.get("layer")]
        assert layers == ["memory_c.rnn", "critic.0", "critic.2"]


def perceptive_meta():
    """ActorCriticPerceptive: picture -> CNN -> visual_proj -> GRU; proprio joins at the actor MLP; the critic is a plain MLP."""
    meta = depth_meta()
    meta["layers"] = [
        layer("depth_encoder.conv.0", "conv", "depth_encoder", 2, 4, sample=True),
        layer("depth_encoder.head.1", "linear", "depth_encoder", 64, 5, sample=True),
        layer("visual_proj.0", "linear", "visual_proj", 5, 9, sample=True),
        layer("memory_a.rnn", "rnn", "memory_a", 9, 10, sample=True),
        layer("actor.0", "linear", "actor", F + 10, 16, sample=True), layer("actor.2", "linear", "actor", 16, 3, output=True, sample=True),
        layer("critic.0", "linear", "critic", 14, 16, sample=True), layer("critic.2", "linear", "critic", 16, 1, output=True, sample=True),
    ]
    return meta


def defm_meta():
    """ActorCriticPerceptive with a frozen DeFM encoder in the observation term: the depth group is 192 features (not H*W pixels,
    though the layout still carries the image size), and there are no depth_encoder layers."""
    meta = perceptive_meta()
    meta["layout"]["depth"]["width"] = 192
    meta["layout"]["depth"]["terms"] = [{"name": "depth", "start": 0, "width": 192, "history": 1}]
    meta["layers"] = [la for la in meta["layers"] if la["group"] != "depth_encoder"]
    return meta


class TestDefmFeatures:
    def test_the_feature_group_feeds_visual_proj_not_the_actor_mlp(self):
        stages = nv.side_stages(defm_meta(), "actor")
        names = {i: s.get("layer") for i, s in enumerate(stages)}
        edges = nv._chain(stages)
        proj = next(i for i, n in names.items() if n == "visual_proj.0")
        mlp = next(i for i, n in names.items() if n == "actor.0")
        assert (1, proj) in edges and (1, mlp) not in edges  # the picture group
        assert (0, mlp) in edges  # proprio still goes straight to the MLP
        assert stages[1]["image"] is None and "frozen encoder features" in stages[1]["label"]

    @pytest.mark.parametrize("mode", ["block", "neuron"])
    def test_it_renders(self, tmp_path, mode):
        run = write_run(tmp_path, fix_sample_columns(defm_meta()))
        out = tmp_path / "view.png"
        nv.render_png(run, str(out), mode=mode, side="actor")
        assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 5000


class TestPerceptiveLayout:
    def test_pipeline_order_and_critic_without_memory(self):
        layers = [s["layer"] for s in nv.side_stages(perceptive_meta(), "actor") if s.get("layer")]
        assert layers == ["depth_encoder.conv.0", "depth_encoder.head.1", "visual_proj.0", "memory_a.rnn", "actor.0", "actor.2"]
        assert [s["layer"] for s in nv.side_stages(perceptive_meta(), "critic") if s.get("layer")] == ["critic.0", "critic.2"]

    def test_proprio_goes_to_the_actor_mlp_and_the_picture_to_the_cnn(self):
        stages = nv.side_stages(perceptive_meta(), "actor")
        edges = nv._chain(stages)
        names = {i: s.get("layer") for i, s in enumerate(stages)}
        proprio, picture = 0, 1
        assert (proprio, next(i for i, n in names.items() if n == "actor.0")) in edges
        assert (picture, next(i for i, n in names.items() if n == "depth_encoder.conv.0")) in edges

    @pytest.mark.parametrize("mode", ["block", "neuron"])
    @pytest.mark.parametrize("side", ["actor", "critic"])
    def test_it_renders(self, tmp_path, mode, side):
        run = write_run(tmp_path, fix_sample_columns(perceptive_meta()))
        out = tmp_path / "view.png"
        nv.render_png(run, str(out), mode=mode, side=side)
        assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 5000


class TestNeuronViewOfCnnAndRnn:
    def draw(self, tmp_path, side):
        import matplotlib.pyplot as plt

        run = nv.Run(write_run(tmp_path, fix_sample_columns(depth_meta())))
        fig, (ax, cax) = plt.subplots(2, 1)
        nv.draw_diagram(ax, cax, run, side, "neuron", run.pick(None))
        return ax

    def test_conv_channels_and_gru_units_are_drawn_as_dots(self, tmp_path):
        ax = self.draw(tmp_path, "actor")
        counts = [len(c.get_offsets()) for c in ax.collections if hasattr(c, "get_offsets") and len(c.get_offsets())]
        # conv.0 (4 ch), conv.2 (6 of 8 ch), head (5), GRU (6 sampled of 10 units; the fixture samples at most 6)
        assert counts[:4] == [4, 6, 5, 6]

    def test_the_gru_shows_its_recurrent_loop(self, tmp_path):
        ax = self.draw(tmp_path, "actor")
        assert any(t.get_text() == "h(t-1)" for t in ax.texts)

    def test_the_critic_gru_is_drawn_as_dots_fed_by_the_inputs(self, tmp_path):
        ax = self.draw(tmp_path, "critic")
        counts = [len(c.get_offsets()) for c in ax.collections if hasattr(c, "get_offsets") and len(c.get_offsets())]
        assert counts[0] == 6  # the GRU's sampled units come first
        assert any(t.get_text() == "inputs (sample)" for t in ax.texts)
        assert any(t.get_text().startswith("RNN") for t in ax.texts)


class TestLiveWindow:
    """The window follows a run that is still writing: new snapshots show up, and a failed refresh never stops the timer."""

    def grow(self, root, upto):
        path = os.path.join(str(root), "probe", "probe.jsonl")
        lines = self.all_lines
        with open(path, "w") as f:
            f.write("\n".join(lines[:upto]) + "\n")

    def make(self, tmp_path, start=2):
        run = write_run(tmp_path, depth_meta(), iters=(0, 25, 50, 75, 100, 125))
        self.all_lines = open(os.path.join(run, "probe", "probe.jsonl")).read().splitlines()
        self.grow(tmp_path, start)
        return nv.Viewer(run, interactive=True)

    def test_a_newer_snapshot_is_shown_and_the_slider_follows_it(self, tmp_path):
        viewer = self.make(tmp_path)
        assert "iteration 25" in viewer.fig._suptitle.get_text()
        self.grow(tmp_path, 5)
        viewer.tick()
        assert "iteration 100" in viewer.fig._suptitle.get_text()
        assert viewer.slider.val == 4 and viewer.live

    def test_dragging_the_slider_turns_live_off_and_it_stays_off(self, tmp_path):
        viewer = self.make(tmp_path, start=4)
        viewer._slider(1)
        assert not viewer.live and viewer.live_box.get_status() == [False]
        self.grow(tmp_path, 6)
        viewer.tick()
        assert not viewer.live and "iteration 25" in viewer.fig._suptitle.get_text()

    def test_ticking_live_again_catches_up(self, tmp_path):
        viewer = self.make(tmp_path, start=4)
        viewer._slider(1)
        viewer.live_box.set_active(0)  # the user ticks "live"
        assert viewer.live
        viewer.tick()
        assert "iteration 75" in viewer.fig._suptitle.get_text()

    def test_a_failing_refresh_is_survived_and_the_next_one_works(self, tmp_path, capsys):
        viewer = self.make(tmp_path)
        real = viewer.run.reload
        viewer.run.reload = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        viewer.tick()  # must not raise: a Tk timer whose callback raises is never rescheduled
        assert "boom" in capsys.readouterr().out
        viewer.run.reload = real
        self.grow(tmp_path, 4)
        viewer.tick()
        assert "iteration 75" in viewer.fig._suptitle.get_text()

    def test_the_title_shows_when_the_files_were_last_checked(self, tmp_path):
        viewer = self.make(tmp_path)
        assert "checked" in viewer.fig._suptitle.get_text()


class TestHeatmap:
    def test_rows_are_terms_and_columns_history_frames(self):
        group = mlp_meta()["layout"]["policy"]
        usage = np.arange(12, dtype=float)  # term-major, frame-major inside a term: ang_vel = [f0(3), f1(3)], joint_pos = [f0(3), f1(3)]
        rows, grid = nv.usage_grid(group, usage)
        assert rows == ["ang_vel", "joint_pos"] and grid.shape == (2, 2)
        assert grid[0].tolist() == [0 + 1 + 2, 3 + 4 + 5] and grid[1].tolist() == [6 + 7 + 8, 9 + 10 + 11]


class TestRender:
    @pytest.mark.parametrize("meta_fn", [mlp_meta, depth_meta], ids=["mlp", "depth"])
    @pytest.mark.parametrize("mode", ["block", "neuron"])
    @pytest.mark.parametrize("side", ["actor", "critic"])
    def test_every_combination_renders_a_png(self, tmp_path, meta_fn, mode, side):
        run = write_run(tmp_path, fix_sample_columns(meta_fn()))
        out = tmp_path / "view.png"
        nv.render_png(run, str(out), mode=mode, side=side)
        assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 5000

    def test_an_earlier_iteration_can_be_shown(self, tmp_path):
        run = write_run(tmp_path, mlp_meta())
        nv.render_png(run, str(tmp_path / "a.png"), iteration=25)

    def test_the_run_folder_or_its_probe_folder_both_work(self, tmp_path):
        run = write_run(tmp_path, mlp_meta())
        nv.render_png(os.path.join(run, "probe"), str(tmp_path / "a.png"))
        nv.render_png(run, str(tmp_path / "b.png"))

    def test_missing_arrays_and_fields_do_not_crash(self, tmp_path):
        run = write_run(tmp_path, depth_meta(), arrays=False, drop=("update_ratio", "dead", "usage_share"))
        for mode in ("block", "neuron"):
            nv.render_png(run, str(tmp_path / f"{mode}.png"), mode=mode)

    def test_a_run_with_no_snapshot_yet_renders_a_waiting_message(self, tmp_path):
        run = write_run(tmp_path, mlp_meta(), iters=(), arrays=False)
        nv.render_png(run, str(tmp_path / "empty.png"))

    def test_a_folder_without_a_probe_is_refused_clearly(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="probe"):
            nv.render_png(str(tmp_path), str(tmp_path / "x.png"))
