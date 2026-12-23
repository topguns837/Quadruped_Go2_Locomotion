# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play / eval rebuild the policy's input layer from the settings saved with each model.

Regression test: playing an older committed model failed with a network size mismatch, because the environment was
always built from today's ``env_cfg.py`` (6 stacked frames, 6-wide command, kp/kd 50/1.0).

Uses the committed models' ``params/env.yaml``. The configs the settings are applied to are stand-ins mirroring
``env_cfg.py``, so no Isaac Sim is needed (stdlib + yaml; the weight check also needs torch).

    python3 -m unittest discover -s src/play/tests
"""

import glob
import os
import subprocess
import sys
import tempfile
import types
import unittest

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
sys.path.insert(0, os.path.dirname(_HERE))
import policy_interface as pi  # noqa: E402

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

VANILLA = "9_10_26_vanilla"
EXPERIMENTAL = "9_13_26_pitch_lean_height_weights_experimental"
PARITY = "10_14_26_real_hardware_parity_tested"
KP40 = "11_04_26_kp40_curriculum"
ITER4 = "11_18_26_iter4_realistic"
STACKED = "11_24_26_obs_stacking_with_height"
# model -> (actor input, critic input)
SUPPORTED = {PARITY: (50, 50), KP40: (47, 50), ITER4: (47, 50), STACKED: (288, 306)}

POLICY_TERMS = ["base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions"]
CLIP = (-50.0, 50.0)


def checkpoint(model: str) -> str:
    found = glob.glob(os.path.join(REPO_ROOT, "models", model, "model_*.pt"))
    return found[0]


def interface(model: str):
    return pi.load_interface(checkpoint(model))


def _fake_mdp():
    names = (
        "logged_base_lin_vel", "logged_base_ang_vel", "logged_projected_gravity", "logged_generated_commands",
        "logged_joint_pos_rel", "logged_joint_vel_rel", "logged_last_action", "JointVelFiltered", "commands_head",
        "commands_obs",
        "base_lin_vel", "base_ang_vel", "projected_gravity", "generated_commands", "joint_pos_rel", "joint_vel_rel",
        "last_action",
    )
    return types.SimpleNamespace(**{n: type(n, (), {}) for n in names})


MDP = _fake_mdp()


class Term:
    def __init__(self, func, params=None, clip=None, scale=None, noise=None):
        self.func, self.params, self.clip, self.scale, self.noise = func, params or {}, clip, scale, noise


class Obj:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _group(terms: dict) -> Obj:
    return Obj(concatenate_terms=True, concatenate_dim=-1, enable_corruption=False, history_length=6,
               flatten_history_dim=True, **terms)


def todays_cfg():
    """Stand-ins mirroring QuadrupedLocomotionEnvCfg_PLAY and the agent config."""
    command = {"command_name": "base_velocity"}
    policy = _group({
        "base_ang_vel": Term(MDP.logged_base_ang_vel, clip=CLIP),
        "projected_gravity": Term(MDP.logged_projected_gravity),
        "velocity_commands": Term(MDP.logged_generated_commands, dict(command)),
        "joint_pos": Term(MDP.logged_joint_pos_rel),
        "joint_vel": Term(MDP.JointVelFiltered, {"noise_amp": 0.0, "cutoff_hz": 10.0}, clip=CLIP),
        "actions": Term(MDP.logged_last_action),
    })
    critic = _group({
        "base_lin_vel": Term(MDP.base_lin_vel, clip=CLIP),
        "base_ang_vel": Term(MDP.base_ang_vel, clip=CLIP),
        "projected_gravity": Term(MDP.projected_gravity),
        "velocity_commands": Term(MDP.generated_commands, dict(command)),
        "joint_pos": Term(MDP.joint_pos_rel),
        "joint_vel": Term(MDP.joint_vel_rel, clip=CLIP),
        "actions": Term(MDP.last_action),
    })
    actuators = {
        name: Obj(effort_limit=effort, saturation_effort=effort, velocity_limit=speed, velocity_limit_sim=500.0,
                  stiffness=50.0, damping=1.0)
        for name, effort, speed in (("hip_thigh", 23.7, 30.1), ("calves", 45.43, 15.7))
    }
    joint_pos = {".*L_hip_joint": 0.1, ".*R_hip_joint": -0.1, "F[L,R]_thigh_joint": 0.8,
                 "R[L,R]_thigh_joint": 1.0, ".*_calf_joint": -1.5}
    env = Obj(
        observations=Obj(policy=policy, critic=critic),
        actions=Obj(joint_pos=Obj(scale=0.25)),
        scene=Obj(robot=Obj(actuators=actuators, init_state=Obj(joint_pos=joint_pos))),
        sim=Obj(dt=0.005),
        decimation=4,
    )
    return env, Obj(obs_groups={"policy": ["policy"], "critic": ["critic"]})


def terms_of(group) -> list:
    return [name for name, value in group.__dict__.items() if isinstance(value, Term)]


def apply(model, env=None, agent=None, **kwargs):
    if env is None:
        env, agent = todays_cfg()
    changes, kept = pi.apply(interface(model), env, agent, mdp=MDP, obs_term_cls=Term, **kwargs)
    return env, agent, changes, kept


class RecordTests(unittest.TestCase):
    def test_input_sizes_of_every_supported_model(self):
        for model, (actor, critic) in SUPPORTED.items():
            with self.subTest(model=model):
                found = interface(model)
                self.assertEqual((found.actor_dim, found.critic_dim), (actor, critic))

    @unittest.skipIf(torch is None or not hasattr(torch, "load"), "torch not available on this interpreter")
    def test_sizes_match_the_network_weights(self):
        for model, expected in SUPPORTED.items():
            with self.subTest(model=model):
                self.assertEqual(pi.checkpoint_dims(checkpoint(model)), expected)

    def test_no_record_beside_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(pi.load_interface(os.path.join(tmp, "model_1.pt")))

    def test_unknown_observation_function_is_a_problem(self):
        """A future term variant must be refused, not silently rebuilt as today's."""
        with open(pi.record_path(checkpoint(STACKED))) as f:
            text = f.read()
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "params"))
            with open(os.path.join(tmp, "params", "env.yaml"), "w") as f:
                f.write(text.replace(":JointVelFiltered", ":JointVelKalman"))
            found = pi.load_interface(os.path.join(tmp, "model_1.pt"))
        self.assertTrue(any("JointVelKalman" in p for p in found.problems), found.problems)


class CommandDimRecordTests(unittest.TestCase):
    """Runs trained since profiles became configuration record the command width as ``command_dim`` (and the critic's
    function as ``commands_obs``). The height range says nothing about it: iter5 pins the height and takes 5 values."""

    def load(self, command_dim: int):
        with open(pi.record_path(checkpoint(ITER4))) as f:
            record = pi._read_record(f)
        record["commands"]["base_velocity"]["ranges"]["height"] = [0.337, 0.337]
        for group in ("policy", "critic"):
            term = record["observations"][group]["velocity_commands"]
            term["params"] = {"command_name": "base_velocity", "command_dim": command_dim}
        record["observations"]["critic"]["velocity_commands"]["func"] = "mdp.diagnostics:commands_obs"
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "params"))
            with open(os.path.join(tmp, "params", "env.yaml"), "w") as f:
                yaml.safe_dump(record, f, sort_keys=False)
            return pi.load_interface(os.path.join(tmp, "model_1.pt"))

    def test_five_values_with_a_pinned_height(self):
        found = self.load(5)
        self.assertEqual(found.problems, ())
        self.assertEqual((found.command_width, found.actor_dim, found.critic_dim), (5, 47, 50))

    def test_six_values(self):
        found = self.load(6)
        self.assertEqual(found.problems, ())
        self.assertEqual((found.command_width, found.actor_dim, found.critic_dim), (6, 48, 51))

    def test_five_values_are_applied_to_both_groups(self):
        env, agent = todays_cfg()
        pi.apply(self.load(5), env, agent, mdp=MDP, obs_term_cls=Term)
        for group in (env.observations.policy, env.observations.critic):
            self.assertIs(group.velocity_commands.func, MDP.commands_head)
            self.assertEqual(group.velocity_commands.params["width"], 5)


class ApplyTests(unittest.TestCase):
    def test_latest_model_changes_nothing(self):
        _, _, changes, kept = apply(STACKED)
        self.assertEqual((changes, kept), ([], []))

    def test_single_frame_five_command_model(self):
        env, agent, changes, _ = apply(ITER4)
        policy, critic = env.observations.policy, env.observations.critic
        self.assertEqual((policy.history_length, critic.history_length), (None, None))
        self.assertEqual(terms_of(policy), POLICY_TERMS)
        self.assertIs(policy.velocity_commands.func, MDP.commands_head)
        self.assertEqual(policy.velocity_commands.params, {"command_name": "base_velocity", "width": 5})
        self.assertIs(critic.velocity_commands.func, MDP.commands_head)
        self.assertIs(policy.joint_vel.func, MDP.logged_joint_vel_rel)
        self.assertEqual(policy.joint_vel.params, {})
        for actuator in env.scene.robot.actuators.values():
            self.assertEqual((actuator.stiffness, actuator.damping), (40.0, 0.8))
        self.assertEqual(agent.obs_groups["critic"], ["critic"])
        self.assertTrue(changes)

    def test_model_with_base_velocity_and_no_critic_group(self):
        env, agent, _, _ = apply(PARITY)
        self.assertEqual(terms_of(env.observations.policy), ["base_lin_vel", *POLICY_TERMS])
        self.assertIs(env.observations.policy.base_lin_vel.func, MDP.logged_base_lin_vel)
        self.assertEqual(agent.obs_groups, {"policy": ["policy"], "critic": ["policy"]})
        self.assertEqual(env.scene.robot.actuators["calves"].stiffness, 25.0)

    def test_switching_back_restores_todays_layout(self):
        env, agent, _, _ = apply(PARITY)
        agent.obs_groups = {"policy": ["policy"], "critic": ["critic"]}
        env, _, _, _ = apply(STACKED, env, agent)
        policy = env.observations.policy
        self.assertEqual(terms_of(policy), POLICY_TERMS)
        self.assertIsNone(policy.base_lin_vel)
        self.assertEqual(policy.history_length, 6)
        self.assertIs(policy.velocity_commands.func, MDP.logged_generated_commands)
        self.assertEqual(policy.velocity_commands.params, {"command_name": "base_velocity"})
        self.assertIs(policy.joint_vel.func, MDP.JointVelFiltered)
        self.assertEqual(policy.joint_vel.params, {"noise_amp": 0.0, "cutoff_hz": 10.0})

    def test_hydra_override_wins_over_the_record(self):
        keys = pi.override_keys(["env.scene.robot.actuators.hip_thigh.damping=1.0"])
        env, _, _, kept = apply(ITER4, overridden=keys)
        self.assertEqual(env.scene.robot.actuators["hip_thigh"].damping, 1.0)
        self.assertEqual(env.scene.robot.actuators["calves"].damping, 0.8)
        self.assertTrue(any("hip_thigh.damping" in line for line in kept), kept)

    def test_override_keys(self):
        got = pi.override_keys(["+env.a.b=1", "agent.c=[1,2]", "~env.d", "--flag", "e"])
        self.assertEqual(got, {"env.a.b", "agent.c", "env.d"})

    def test_old_robot_setup_is_refused_on_one_line(self):
        for model in (VANILLA, EXPERIMENTAL):
            with self.subTest(model=model):
                with self.assertRaises(pi.UnsupportedModel) as ctx:
                    apply(model)
                message = str(ctx.exception)
                self.assertNotIn("\n", message)
                self.assertIn("base_legs", message)

    def test_a_refused_model_leaves_the_config_untouched(self):
        env, agent = todays_cfg()
        with self.assertRaises(pi.UnsupportedModel):
            apply(VANILLA, env, agent)
        self.assertEqual(env.observations.policy.history_length, 6)
        self.assertEqual(env.scene.robot.actuators["calves"].stiffness, 50.0)


class SizeCheckTests(unittest.TestCase):
    """The last line of defence, e.g. for a checkpoint copied away from its settings."""

    def check(self, obs_dims, groups):
        original = pi.checkpoint_dims, pi.checkpoint_picture
        pi.checkpoint_dims, pi.checkpoint_picture = lambda path: (47, 50), lambda path: None
        try:
            return pi.dimension_error("model_1.pt", obs_dims, groups)
        finally:
            pi.checkpoint_dims, pi.checkpoint_picture = original

    def test_matching_sizes_pass(self):
        groups = {"policy": ["policy"], "critic": ["critic"]}
        self.assertIsNone(self.check({"policy": (47,), "critic": (50,)}, groups))

    def test_mismatch_is_one_readable_line(self):
        groups = {"policy": ["policy"], "critic": ["critic"]}
        message = self.check({"policy": (288,), "critic": (306,)}, groups)
        self.assertNotIn("\n", message)
        for number in ("47", "50", "288", "306"):
            self.assertIn(number, message)

    def test_a_different_critic_alone_is_not_an_error_because_play_never_uses_it(self):
        groups = {"policy": ["policy"], "critic": ["critic"]}
        dims = {"policy": (47,), "critic": (306,)}
        self.assertIsNone(self.check(dims, groups))
        original = pi.checkpoint_dims
        pi.checkpoint_dims = lambda path: (47, 50)
        try:
            self.assertTrue(pi.critic_differs("model_1.pt", dims, groups))
            self.assertFalse(pi.critic_differs("model_1.pt", {"policy": (47,), "critic": (50,)}, groups))
        finally:
            pi.checkpoint_dims = original

    def test_a_wrong_actor_is_still_an_error_whatever_the_critic(self):
        groups = {"policy": ["policy"], "critic": ["critic"]}
        message = self.check({"policy": (288,), "critic": (50,)}, groups)
        self.assertIn("288", message)


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class DepthPolicySizeTests(unittest.TestCase):
    """A depth policy's actor MLP reads proprio + the GRU output, not the sum of the observation groups (play.py --terrain on Train C)."""

    GROUPS = {"policy": ["policy", "depth"], "critic": ["critic", "terrain"]}

    def saved(self, tmp, features=192, cnn=False, hidden=64, proprio=47, critic=245):
        state = {
            "actor.0.weight": torch.zeros(256, proprio + hidden),
            "critic.0.weight": torch.zeros(256, critic),
            "memory_a.rnn.weight_hh_l0": torch.zeros(3 * hidden, hidden),
            "visual_proj.0.weight": torch.zeros(128, 64 if cnn else features),
        }
        if cnn:
            state["depth_encoder.head.1.weight"] = torch.zeros(64, 10)
        path = os.path.join(tmp, "model_1.pt")
        torch.save({"model_state_dict": state}, path)
        return path

    def test_reads_the_gru_size_and_the_feature_width(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(pi.checkpoint_picture(self.saved(tmp)), (64, 192))
            self.assertEqual(pi.checkpoint_picture(self.saved(tmp, cnn=True)), (64, None))  # its own CNN: raw pixels in

    def test_a_plain_mlp_has_no_picture(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model_1.pt")
            torch.save({"model_state_dict": {"actor.0.weight": torch.zeros(4, 47), "critic.0.weight": torch.zeros(4, 50)}}, path)
            self.assertIsNone(pi.checkpoint_picture(path))

    def test_features_policy_fits_proprio_plus_gru_not_proprio_plus_features(self):
        dims = {"policy": (47,), "depth": (192,), "critic": (50,), "terrain": (195,)}
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(pi.dimension_error(self.saved(tmp), dims, self.GROUPS))  # 47 + 64 = 111, not 47 + 192

    def test_cnn_policy_reads_raw_pixels(self):
        dims = {"policy": (47,), "depth": (6360,), "critic": (50,), "terrain": (195,)}
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(pi.dimension_error(self.saved(tmp, cnn=True), dims, self.GROUPS))

    def test_wrong_feature_width_names_the_encoder_switch(self):
        dims = {"policy": (47,), "depth": (6360,), "critic": (50,), "terrain": (195,)}  # raw pixels, but the model reads DeFM features
        with tempfile.TemporaryDirectory() as tmp:
            message = pi.dimension_error(self.saved(tmp), dims, self.GROUPS)
        self.assertIn("192", message)
        self.assertIn("env.depth.encoder", message)

    def test_wrong_proprio_width_is_still_an_error(self):
        dims = {"policy": (288,), "depth": (192,), "critic": (50,), "terrain": (195,)}
        with tempfile.TemporaryDirectory() as tmp:
            message = pi.dimension_error(self.saved(tmp), dims, self.GROUPS)
        self.assertIn("111", message)
        self.assertIn("288", message + "288")  # built width is proprio 288 + gru 64 = 352
        self.assertIn("352", message)


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class ActorOnlyLoadTests(unittest.TestCase):
    def test_loads_the_actor_and_noise_but_not_the_critic(self):
        class Policy(torch.nn.Module):
            def __init__(self, critic_in):
                super().__init__()
                self.actor = torch.nn.Linear(4, 2)
                self.critic = torch.nn.Linear(critic_in, 1)
                self.log_std = torch.nn.Parameter(torch.zeros(2))

        saved = Policy(9)  # trained with a critic that read 9 inputs
        torch.nn.init.constant_(saved.actor.weight, 0.5)
        saved.log_std.data += 0.7
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model_1.pt")
            torch.save({"model_state_dict": saved.state_dict()}, path)
            runner = types.SimpleNamespace(alg=types.SimpleNamespace(policy=Policy(5)))  # play builds a 5-input critic
            pi.load_actor_only(runner, path)
            policy = runner.alg.policy
            self.assertTrue(torch.equal(policy.actor.weight, saved.actor.weight))
            self.assertTrue(torch.equal(policy.log_std, saved.log_std))
            self.assertEqual(tuple(policy.critic.weight.shape), (1, 5))

    def test_a_wrong_actor_width_still_fails(self):
        class Policy(torch.nn.Module):
            def __init__(self, actor_in):
                super().__init__()
                self.actor = torch.nn.Linear(actor_in, 2)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model_1.pt")
            torch.save({"model_state_dict": Policy(4).state_dict()}, path)
            runner = types.SimpleNamespace(alg=types.SimpleNamespace(policy=Policy(6)))
            with self.assertRaises(RuntimeError):
                pi.load_actor_only(runner, path)


class ImportBeforeIsaacSimTests(unittest.TestCase):
    """play.py and eval import these modules BEFORE Isaac Sim starts. Nothing beyond the standard library may be loaded
    at that point: an earlier version pulled in PyYAML and its compiled extension there."""

    def test_modules_imported_before_the_app_load_only_the_standard_library(self):
        script = (
            "import sys; sys.path[:0] = sys.argv[1:]\n"
            "before = set(sys.modules)\n"
            "import cli_args, model_paths, policy_interface\n"
            "ours = {'cli_args', 'model_paths', 'policy_interface'}\n"
            "print(sorted({m.split('.')[0] for m in set(sys.modules) - before} - ours - set(sys.stdlib_module_names)))\n"
        )
        paths = [os.path.join(REPO_ROOT, "src", "common"), os.path.join(REPO_ROOT, "src", "play")]
        proc = subprocess.run([sys.executable, "-c", script, *paths], capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "[]")


class DeployProfileTests(unittest.TestCase):
    def profile(self, name: str) -> str:
        return os.path.join(REPO_ROOT, "src", "deploy", "profiles", f"{name}.yaml")

    def test_matching_profile_reports_nothing(self):
        self.assertEqual(pi.deploy_differences(interface(ITER4), self.profile("go2_locomotion")), [])
        self.assertEqual(pi.deploy_differences(interface(STACKED), self.profile("go2_obs_stacking")), [])

    def test_wrong_profile_reports_each_setting(self):
        text = "\n".join(pi.deploy_differences(interface(STACKED), self.profile("go2_locomotion")))
        for key in ("history_length", "kp", "kd", "joint_vel_filter_hz"):
            self.assertIn(key, text)
        self.assertNotIn("action_scale", text)

    def test_mujoco_config_carries_the_trained_values(self):
        with open(self.profile("go2_obs_stacking")) as f:
            base = yaml.safe_load(f)
        got = pi.with_model_settings(base, interface(PARITY))
        self.assertEqual((got["kp"], got["kd"], got["history_length"], got["joint_vel_filter_hz"]), (25.0, 0.5, 1, None))
        self.assertEqual(got["isaac_joint_order"], base["isaac_joint_order"])
        self.assertEqual(base["kp"], 50.0, "the input must not be modified")


if __name__ == "__main__":
    unittest.main()
