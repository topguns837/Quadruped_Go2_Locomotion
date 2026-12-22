# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The perceptive actor-critic (agents/actor_critic_depth.py ``ActorCriticPerceptive``) and the iter4 warm start (agents/warm_start.py).

torch + rsl_rl only, no simulator. Run in the container: ``python.sh -m pytest src/env/tests/test_actor_critic_perceptive.py``.

    actor : proprio (47) ------------------------------------------------+
            depth -> encoder -> Linear -> GRU (only the picture is recurrent) -> h  +--> [proprio | h] -> MLP -> action
    critic: [critic, terrain] -> MLP                                     (plain MLP, as in A / B / iter4: no memory)
"""

import importlib.util
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")
from rsl_rl.utils import split_and_pad_trajectories  # noqa: E402
from tensordict import TensorDict  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.join(HERE, "..", "quadruped_go2_locomotion", "agents")
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(AGENTS, filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


acd = load("actor_critic_depth", "actor_critic_depth.py")
ws = load("warm_start", "warm_start.py")

N, H, W = 5, 60, 106
PROPRIO, CRITIC, TERRAIN, ACTIONS = 47, 50, 195, 12
HIDDEN_RNN, PROJ, LATENT = 24, 40, 16
GROUPS = {"policy": ["policy", "depth"], "critic": ["critic", "terrain"]}
ITER4 = os.path.join(REPO, "models", "11_18_26_iter4_realistic", "model_24999.pt")
needs_iter4 = pytest.mark.skipif(not os.path.isfile(ITER4), reason="models/11_18_26_iter4_realistic/model_24999.pt is missing")


def make_obs(n=N, depth_value=None, seed=None):
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    d = torch.rand(n, H * W, generator=g) * 2.0 if depth_value is None else torch.full((n, H * W), depth_value)
    return TensorDict(
        {"policy": torch.randn(n, PROPRIO, generator=g), "depth": d, "critic": torch.randn(n, CRITIC, generator=g),
         "terrain": torch.randn(n, TERRAIN, generator=g)}, batch_size=[n])


def make_model(**kw):
    args = dict(actor_hidden_dims=[64, 32], critic_hidden_dims=[64, 32], rnn_type="gru", rnn_hidden_dim=HIDDEN_RNN, depth_h=H,
                depth_w=W, depth_latent=LATENT, visual_proj_dim=PROJ, noise_std_type="log", depth_channels=[4, 4, 4])
    args.update(kw)
    return acd.ActorCriticPerceptive(make_obs(), GROUPS, ACTIONS, **args)


class TestStructure:
    def test_the_mlp_reads_proprio_and_the_gru_output_and_only_the_picture_is_recurrent(self):
        m = make_model()
        assert m.actor[0].in_features == PROPRIO + HIDDEN_RNN
        assert m.memory_a.rnn.input_size == PROJ
        assert m.critic[0].in_features == CRITIC + TERRAIN
        assert not hasattr(m, "memory_c")

    def test_shapes(self):
        m = make_model()
        obs = make_obs()
        assert m.act(obs).shape == (N, ACTIONS)
        assert m.act_inference(obs).shape == (N, ACTIONS)
        assert m.evaluate(obs).shape == (N, 1)

    def test_the_critic_has_no_memory(self):
        m = make_model()
        obs = make_obs(seed=1)
        a = m.evaluate(obs)
        m.act(make_obs(seed=2))  # moves the actor's memory
        assert torch.equal(a, m.evaluate(obs))

    def test_hidden_states_are_none_before_the_first_step_then_a_tensor_and_a_dummy(self):
        m = make_model()
        assert m.get_hidden_states() == (None, None)
        m.act(make_obs())
        actor_h, critic_h = m.get_hidden_states()
        assert actor_h.shape == (1, N, HIDDEN_RNN)
        assert critic_h.shape == (1, N, 1)  # RSL-RL's rollout storage needs a tensor for the critic too

    def test_hidden_state_resets_for_done_envs_only(self):
        m = make_model()
        m.act(make_obs())
        before = m.memory_a.hidden_state.clone()
        m.reset(torch.tensor([1, 0, 0, 1, 0]))
        after = m.memory_a.hidden_state
        assert (after[..., [0, 3], :] == 0).all()
        assert torch.equal(after[..., [1, 2, 4], :], before[..., [1, 2, 4], :])

    def test_an_image_size_that_disagrees_with_the_camera_is_refused(self):
        with pytest.raises(ValueError, match="depth_h x depth_w"):
            make_model(depth_h=H + 1)

    def test_the_precomputed_feature_mode_takes_a_feature_group_instead_of_pixels(self):
        obs = TensorDict({"policy": torch.randn(N, PROPRIO), "depth": torch.randn(N, 192), "critic": torch.randn(N, CRITIC),
                          "terrain": torch.randn(N, TERRAIN)}, batch_size=[N])
        m = acd.ActorCriticPerceptive(obs, GROUPS, ACTIONS, actor_hidden_dims=[64, 32], critic_hidden_dims=[64, 32],
                                      rnn_type="gru", rnn_hidden_dim=HIDDEN_RNN, encoder="features", visual_proj_dim=PROJ,
                                      noise_std_type="log")
        assert not hasattr(m, "depth_encoder") and m.visual_proj[0].in_features == 192
        assert m.act(obs).shape == (N, ACTIONS)


class TestBatchMode:
    def test_the_update_pass_with_trajectory_padding_matches_stepping(self):
        """The PPO update gets (T, B, ...) trajectories split at episode ends, padded, with masks. Actions and values must equal
        the ones taken while stepping (hidden state reset after a done)."""
        torch.manual_seed(0)
        m = make_model().eval()
        T = 6
        steps = [make_obs(seed=10 + t) for t in range(T)]
        dones = torch.zeros(T, N, dtype=torch.bool)
        dones[2, 0] = True  # env 0 ends after step 2 -> its trajectory splits in two
        dones[4, 3] = True
        means, values = [], []
        m.reset()
        for t, o in enumerate(steps):
            if t == 0:
                m.act(o)
                m.reset()
            means.append(m.act_inference(o))
            values.append(m.evaluate(o))
            m.reset(dones[t].long())
        stacked = TensorDict({k: torch.stack([s[k] for s in steps]) for k in steps[0].keys()}, batch_size=[T, N])
        padded_obs, masks = split_and_pad_trajectories(stacked, dones)
        n_traj = masks.shape[1]
        h0 = torch.zeros(1, n_traj, HIDDEN_RNN)  # every trajectory starts from zeros here (no earlier history)
        m.act(padded_obs, masks=masks, hidden_state=h0)
        value = m.evaluate(padded_obs, masks=masks, hidden_state=torch.zeros(1, n_traj, 1))
        assert m.action_mean.shape == (T, N, ACTIONS) and value.shape == (T, N, 1)
        torch.testing.assert_close(m.action_mean, torch.stack(means), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(value, torch.stack(values), atol=1e-5, rtol=1e-5)

    def test_gradient_reaches_the_encoder_the_projection_the_gru_and_both_mlps(self):
        m = make_model()
        for p in m.parameters():
            p.grad = None
        obs = make_obs()
        # the new visual columns of actor.0 start at zero in a warm start; here (random init) they are not, so everything gets gradient
        m.act(obs)
        (m.get_actions_log_prob(m.distribution.sample()).sum() + m.evaluate(obs).sum()).backward()
        missing = [n for n, p in m.named_parameters() if p.grad is None]
        assert missing == []


class TestNormalisation:
    def test_normalisation_is_not_supported_and_says_so(self):
        with pytest.raises(ValueError, match="normalis"):
            make_model(actor_obs_normalization=True)


class TestFreezing:
    def test_freezing_the_trunk_blocks_old_weights_but_not_the_new_columns_encoder_or_gru(self):
        m = make_model()
        with torch.no_grad():
            m.actor[0].weight[:, PROPRIO:] = 0.0  # as after a warm start
        m.freeze_actor_trunk(True, keep_columns=PROPRIO)
        obs = make_obs()
        m.act(obs)
        m.get_actions_log_prob(m.distribution.sample()).sum().backward()
        g0 = m.actor[0].weight.grad
        assert g0[:, :PROPRIO].abs().sum() == 0 and g0[:, PROPRIO:].abs().sum() > 0
        assert m.actor[2].weight.grad is None and m.actor[0].bias.grad is None and m.log_std.grad is None  # frozen: no gradient at all
        assert m.memory_a.rnn.weight_ih_l0.grad is not None and m.visual_proj[0].weight.grad is not None
        m.freeze_actor_trunk(False)
        for p in m.parameters():
            p.grad = None
        m.reset()  # a fresh memory: the last pass's graph is gone (training detaches it between iterations)
        m.act(obs)
        m.get_actions_log_prob(m.distribution.sample()).sum().backward()
        assert m.actor[0].weight.grad[:, :PROPRIO].abs().sum() > 0 and m.actor[2].weight.grad.abs().sum() > 0


class TestWarmStart:
    @needs_iter4
    def test_iteration_zero_actions_and_values_equal_iter4s_exactly(self):
        """The iter4 actor and critic go into the perceptive network; the new inputs (the picture, the terrain) start at zero weight."""
        from rsl_rl.modules import ActorCritic

        state = torch.load(ITER4, map_location="cpu", weights_only=False)["model_state_dict"]
        parent = ActorCritic(TensorDict({"policy": torch.zeros(2, PROPRIO), "critic": torch.zeros(2, CRITIC)}, batch_size=[2]),
                             {"policy": ["policy"], "critic": ["critic"]}, ACTIONS, actor_hidden_dims=[256, 512, 128],
                             critic_hidden_dims=[256, 512, 128], noise_std_type="log", init_noise_std=1.0)
        parent.load_state_dict(state)
        child = make_model(actor_hidden_dims=[256, 512, 128], critic_hidden_dims=[256, 512, 128])
        report = ws.apply_warm_start(child, state)
        obs = make_obs(seed=3)
        parent_obs = TensorDict({"policy": obs["policy"], "critic": obs["critic"]}, batch_size=[N])
        child.eval(), parent.eval()
        # float32 round-off only: the extra zero columns change the order of the summation (about 1e-7 relative)
        torch.testing.assert_close(child.act_inference(obs), parent.act_inference(parent_obs), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(child.evaluate(obs), parent.evaluate(parent_obs), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(child.log_std, parent.log_std)
        assert report["zero_columns"] == {"actor.0.weight": HIDDEN_RNN, "critic.0.weight": TERRAIN}

    @needs_iter4
    def test_a_different_picture_does_not_change_the_action_until_the_new_columns_have_learned(self):
        state = torch.load(ITER4, map_location="cpu", weights_only=False)["model_state_dict"]
        child = make_model(actor_hidden_dims=[256, 512, 128], critic_hidden_dims=[256, 512, 128])
        ws.apply_warm_start(child, state)
        child.eval()
        base = make_obs(seed=4)
        near = TensorDict({**{k: base[k] for k in base.keys()}, "depth": torch.full((N, H * W), 0.5)}, batch_size=[N])
        far = TensorDict({**{k: base[k] for k in base.keys()}, "depth": torch.full((N, H * W), 1.9)}, batch_size=[N])
        a = child.act_inference(near)
        child.reset()
        b = child.act_inference(far)
        assert torch.equal(a, b)

    def test_widening_copies_the_leading_columns_and_zeroes_the_rest(self):
        src = {"w.weight": torch.arange(6.0).reshape(2, 3), "w.bias": torch.tensor([1.0, 2.0])}
        dst = {"w.weight": torch.ones(2, 5), "w.bias": torch.zeros(2)}
        out, report = ws.widen_state_dict(dst, src)
        assert out["w.weight"].tolist() == [[0, 1, 2, 0, 0], [3, 4, 5, 0, 0]] and out["w.bias"].tolist() == [1.0, 2.0]
        assert report["zero_columns"] == {"w.weight": 2}

    def test_a_source_key_the_target_lacks_or_a_shape_that_cannot_be_widened_is_an_error(self):
        with pytest.raises(ValueError, match="no counterpart"):
            ws.widen_state_dict({"a.weight": torch.zeros(2, 2)}, {"b.weight": torch.zeros(2, 2)})
        with pytest.raises(ValueError, match="cannot be widened"):
            ws.widen_state_dict({"w.weight": torch.zeros(3, 5)}, {"w.weight": torch.zeros(2, 3)})  # more rows
        with pytest.raises(ValueError, match="cannot be widened"):
            ws.widen_state_dict({"w.weight": torch.zeros(2, 2)}, {"w.weight": torch.zeros(2, 3)})  # fewer columns

    def test_the_perceptive_only_parameters_are_left_untouched(self):
        m = make_model()
        before = {k: v.clone() for k, v in m.state_dict().items() if k.startswith(("depth_encoder", "visual_proj", "memory_a"))}
        src = {k: v.clone() for k, v in m.state_dict().items() if k.startswith(("actor", "critic", "log_std"))}
        ws.apply_warm_start(m, src)
        for k, v in before.items():
            assert torch.equal(m.state_dict()[k], v)
