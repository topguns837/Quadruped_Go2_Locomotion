# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The depth actor-critic (agents/actor_critic_depth.py): torch + rsl_rl only, no simulator.

Run in the container: ``python.sh -m pytest src/env/tests/test_actor_critic_depth.py``.
"""

import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")
from tensordict import TensorDict  # noqa: E402

HERE = os.path.dirname(__file__)
PATH = os.path.join(HERE, "..", "quadruped_go2_locomotion", "agents", "actor_critic_depth.py")
spec = importlib.util.spec_from_file_location("actor_critic_depth", PATH)
acd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acd)

N, H, W = 5, 60, 106
PROPRIO, CRITIC, TERRAIN, LATENT, ACTIONS = 288, 306, 195, 32, 12
GROUPS = {"policy": ["policy", "depth"], "critic": ["critic", "terrain"]}


def make_obs(n=N, depth=None):
    d = torch.rand(n, H * W) * 2.0 if depth is None else depth
    return TensorDict(
        {
            "policy": torch.randn(n, PROPRIO),
            "depth": d,
            "critic": torch.randn(n, CRITIC),
            "terrain": torch.randn(n, TERRAIN),
        },
        batch_size=[n],
    )


def make_model(**kw):
    args = dict(
        actor_hidden_dims=[64, 32],
        critic_hidden_dims=[64, 32],
        rnn_type="gru",
        rnn_hidden_dim=48,
        depth_h=H,
        depth_w=W,
        depth_latent=LATENT,
        depth_near=0.28,
        depth_far=2.0,
        critic_obs_normalization=True,
        actor_obs_normalization=True,
    )
    args.update(kw)
    return acd.ActorCriticDepthRecurrent(make_obs(), GROUPS, ACTIONS, **args)


class TestDepthEncoder:
    def test_output_has_the_latent_width_for_any_leading_dims(self):
        enc = acd.DepthEncoder(H, W, latent=LATENT, near=0.28, far=2.0)
        assert enc(torch.rand(N, H * W)).shape == (N, LATENT)
        assert enc(torch.rand(4, N, H * W)).shape == (4, N, LATENT)

    def test_leading_dims_do_not_change_the_result(self):
        enc = acd.DepthEncoder(H, W, latent=LATENT, near=0.28, far=2.0).eval()
        x = torch.rand(3, N, H * W) * 2
        flat = enc(x.reshape(3 * N, -1)).reshape(3, N, -1)
        assert torch.allclose(enc(x), flat, atol=1e-6)

    def test_scaling_marks_invalid_pixels_and_clips_range(self):
        enc = acd.DepthEncoder(H, W, latent=LATENT, near=0.28, far=2.0)
        d = torch.tensor([[0.0, 1.0, 2.0, 5.0]])
        img = enc.preprocess(d)  # (1, 2, 1, 4) when given a 4-pixel "image"
        depth, valid = img[:, 0].flatten(), img[:, 1].flatten()
        assert valid.tolist() == [0.0, 1.0, 1.0, 1.0]
        assert depth[0].item() == 0.0 and depth[2].item() == pytest.approx(1.0) and depth[3].item() == 1.0
        assert depth[1].item() == pytest.approx(0.5)

    def test_wrong_pixel_count_is_rejected(self):
        enc = acd.DepthEncoder(H, W, latent=LATENT, near=0.28, far=2.0)
        with pytest.raises(ValueError):
            enc(torch.rand(N, H * W - 1))


class TestActorCritic:
    def test_actor_input_is_proprio_plus_latent_not_the_pixels(self):
        m = make_model()
        assert m.memory_a.rnn.input_size == PROPRIO + LATENT
        assert m.memory_c.rnn.input_size == CRITIC + TERRAIN

    def test_shapes(self):
        m = make_model()
        obs = make_obs()
        assert m.act(obs).shape == (N, ACTIONS)
        assert m.act_inference(obs).shape == (N, ACTIONS)
        assert m.evaluate(obs).shape == (N, 1)

    def test_zero_depth_gives_finite_actions(self):
        m = make_model()
        obs = make_obs(depth=torch.zeros(N, H * W))
        assert torch.isfinite(m.act(obs)).all()

    def test_depth_changes_the_action(self):
        m = make_model().eval()
        near, far = torch.full((N, H * W), 0.5), torch.full((N, H * W), 1.8)
        base = make_obs()
        a_near = m.act_inference(TensorDict({**{k: base[k] for k in base.keys()}, "depth": near}, batch_size=[N]))
        m.reset()
        a_far = m.act_inference(TensorDict({**{k: base[k] for k in base.keys()}, "depth": far}, batch_size=[N]))
        assert not torch.allclose(a_near, a_far)

    def test_gradient_reaches_the_encoder(self):
        m = make_model()
        m.act(make_obs())
        m.get_actions_log_prob(m.distribution.sample()).sum().backward()
        grads = [p.grad for p in m.depth_encoder.parameters()]
        assert all(g is not None for g in grads) and any(g.abs().sum() > 0 for g in grads)

    def test_hidden_state_resets_for_done_envs_only(self):
        m = make_model()
        m.act(make_obs())
        before = m.memory_a.hidden_state.clone()
        dones = torch.tensor([1, 0, 0, 1, 0])
        m.reset(dones)
        after = m.memory_a.hidden_state
        assert (after[..., [0, 3], :] == 0).all()
        assert torch.equal(after[..., [1, 2, 4], :], before[..., [1, 2, 4], :])

    def test_update_shape_batch_mode_matches_stepping(self):
        """The PPO update feeds (T, B, ...) with masks; the log-probs must match the ones taken while stepping."""
        m = make_model().eval()
        T = 4
        steps = [make_obs() for _ in range(T)]
        m.reset()
        h0 = None
        outs = []
        for t, o in enumerate(steps):
            if t == 0:
                m.act(o)  # creates the hidden state
                h0 = torch.zeros_like(m.memory_a.hidden_state)
                m.reset()
            outs.append(m.act_inference(o))
        stacked = TensorDict({k: torch.stack([s[k] for s in steps]) for k in steps[0].keys()}, batch_size=[T, N])
        masks = torch.ones(T, N, dtype=torch.bool)
        m.act(stacked, masks=masks, hidden_state=h0)
        batch_mean = m.action_mean
        assert batch_mean.shape == (T, N, ACTIONS)
        assert torch.allclose(batch_mean, torch.stack(outs), atol=1e-5)

    def test_update_normalization_learns_proprio_only(self):
        m = make_model()
        m.train()
        obs = make_obs()
        obs["policy"] += 5.0
        m.update_normalization(obs)
        assert m.proprio_normalizer.mean.abs().mean() > 1.0
        assert m.proprio_normalizer.mean.shape[0] == PROPRIO
        assert m.critic_obs_normalizer.mean.shape[0] == CRITIC + TERRAIN

    def test_state_dict_roundtrip(self):
        a, b = make_model(), make_model()
        assert b.load_state_dict(a.state_dict()) is True
        obs = make_obs()
        a.eval(), b.eval()
        assert torch.allclose(a.act_inference(obs), b.act_inference(obs))


def test_the_runner_can_find_the_class_by_name_after_registration():
    """rsl_rl builds the policy with ``eval(class_name)`` in its own module, so the name must be put there."""
    import rsl_rl.runners.on_policy_runner as opr

    acd.register_with_runner()
    assert eval("ActorCriticDepthRecurrent", vars(opr)) is acd.ActorCriticDepthRecurrent
    acd.register_with_runner()  # idempotent


def test_an_image_size_that_disagrees_with_the_camera_is_refused_at_construction():
    with pytest.raises(ValueError, match="depth_h x depth_w"):
        make_model(depth_h=H + 1)
