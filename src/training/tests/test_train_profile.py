# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pure-Python tests for src/training/train_profile.py (no torch / Isaac Sim imports needed)."""

import contextlib
import io
import os
import re
import shutil
import sys
import tempfile
import textwrap
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import train_profile as tp  # noqa: E402


def write_yaml(text: str, auto_num_phases: bool = True) -> str:
    """Write dedented YAML to a temp file and return its path.

    ``num_phases`` is required by the loader. Fixtures that are about something else get it added automatically
    (counted from the ``- name:`` phase entries) so they stay short; pass ``auto_num_phases=False`` to test the
    num_phases rules themselves.
    """
    text = textwrap.dedent(text)
    if auto_num_phases and "num_phases" not in text:
        n = len(re.findall(r"^\s*-\s*\{?\s*name\s*:", text, re.M))
        if n:
            text = f"num_phases: {n}\n" + text
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return path


VALID_3PHASE = """
    experiment_name: go2_test
    run_dir: run_test
    task: Quadruped-Locomotion-Go2
    num_envs: 2048
    phases:
      - name: clean
        iterations: 1000
        batched: true
        batch_iterations: 500
        overrides:
          env.events.push_robot_force.params.max_force: 5.0
      - name: realistic
        iterations: 2000
        batched: true
        batch_iterations: 1000
        overrides:
          env:
            events:
              push_robot_force:
                params:
                  max_force: 15.0
            rewards:
              termination_penalty:
                weight: -750.0
      - name: finish
        iterations: 500
        batched: false
        overrides: {}
"""


class LoadProfile(unittest.TestCase):
    def test_loads_three_phases(self):
        prof = tp.load_profile(write_yaml(VALID_3PHASE))
        self.assertEqual(prof.experiment_name, "go2_test")
        self.assertEqual(prof.run_dir, "run_test")
        self.assertEqual(prof.task, "Quadruped-Locomotion-Go2")
        self.assertEqual(prof.num_envs, 2048)
        self.assertEqual([p.name for p in prof.phases], ["clean", "realistic", "finish"])
        self.assertEqual([p.iterations for p in prof.phases], [1000, 2000, 500])
        self.assertEqual([p.batched for p in prof.phases], [True, True, False])
        self.assertEqual(prof.phases[0].batch_iterations, 500)

    def test_nested_and_dotted_overrides_both_parse(self):
        prof = tp.load_profile(write_yaml(VALID_3PHASE))
        flat = tp.flatten_overrides(prof.phases[1].overrides)
        self.assertIn("env.events.push_robot_force.params.max_force=15.0", flat)
        self.assertIn("env.rewards.termination_penalty.weight=-750.0", flat)


class FlattenOverrides(unittest.TestCase):
    def test_nested_to_dotted(self):
        d = {"env": {"events": {"push_robot_force": {"params": {"max_force": 15.0}}}}}
        self.assertEqual(
            tp.flatten_overrides(d), ["env.events.push_robot_force.params.max_force=15.0"]
        )

    def test_predotted_passthrough(self):
        d = {"env.rewards.stand_still.weight": 5.0}
        self.assertEqual(tp.flatten_overrides(d), ["env.rewards.stand_still.weight=5.0"])

    def test_mixed_nested_and_dotted_sorted(self):
        d = {"env.rewards.stand_still.weight": 5.0, "agent": {"max_iterations": 10}}
        # sorted for determinism
        self.assertEqual(
            tp.flatten_overrides(d),
            ["agent.max_iterations=10", "env.rewards.stand_still.weight=5.0"],
        )

    def test_value_formatting(self):
        d = {
            "a.i": 7,
            "a.f": 15.0,
            "a.neg": -750.0,
            "a.btrue": True,
            "a.bfalse": False,
            "a.none": None,
            "a.s": "flat",
            "a.lst": [0.5, 2.0],
            "a.tup": (-5, 5),
        }
        got = dict(x.split("=", 1) for x in tp.flatten_overrides(d))
        self.assertEqual(got["a.i"], "7")
        self.assertEqual(got["a.f"], "15.0")
        self.assertEqual(got["a.neg"], "-750.0")
        self.assertEqual(got["a.btrue"], "True")  # matches repo usage (env...debug_vis=False)
        self.assertEqual(got["a.bfalse"], "False")
        self.assertEqual(got["a.none"], "null")  # Hydra/OmegaConf disable
        self.assertEqual(got["a.s"], "flat")
        self.assertEqual(got["a.lst"], "[0.5,2.0]")  # no spaces
        self.assertEqual(got["a.tup"], "[-5,5]")


class PhaseBoundaries(unittest.TestCase):
    def test_single_phase(self):
        prof = tp.load_profile(write_yaml("""
            experiment_name: e
            run_dir: r
            phases:
              - {name: a, iterations: 1000, batched: false}
        """))
        self.assertEqual(tp.phase_boundaries(prof), [(0, 1000)])

    def test_cumulative(self):
        prof = tp.load_profile(write_yaml(VALID_3PHASE))
        self.assertEqual(tp.phase_boundaries(prof), [(0, 1000), (1000, 3000), (3000, 3500)])


class BuildCommand(unittest.TestCase):
    def setUp(self):
        self.prof = tp.load_profile(write_yaml(VALID_3PHASE))

    def test_batched_phase_argv(self):
        argv = tp.build_batched_command(self.prof, 0)
        self.assertIn("src/training/train_batched.sh", " ".join(argv))
        self.assertEqual(self._val(argv, "--experiment_name"), "go2_test")
        self.assertEqual(self._val(argv, "--run_dir"), "run_test")
        self.assertEqual(self._val(argv, "--total_iterations"), "1000")  # cumulative end of phase 0
        self.assertEqual(self._val(argv, "--batch_iterations"), "500")
        self.assertEqual(self._val(argv, "--num_envs"), "2048")
        self.assertIn("env.events.push_robot_force.params.max_force=5.0", argv)

    def test_phase2_total_is_cumulative(self):
        argv = tp.build_batched_command(self.prof, 1)
        self.assertEqual(self._val(argv, "--total_iterations"), "3000")
        self.assertEqual(self._val(argv, "--batch_iterations"), "1000")

    def test_unbatched_phase_batch_equals_iters(self):
        argv = tp.build_batched_command(self.prof, 2)
        self.assertEqual(self._val(argv, "--total_iterations"), "3500")
        self.assertEqual(self._val(argv, "--batch_iterations"), "500")  # == phase iterations

    def test_cli_override_appended_after_phase_override(self):
        # same key in both -> CLI must appear LATER so Hydra's last-wins makes it win
        argv = tp.build_batched_command(
            self.prof, 0, cli_overrides=["env.events.push_robot_force.params.max_force=99.0"]
        )
        i_phase = argv.index("env.events.push_robot_force.params.max_force=5.0")
        i_cli = argv.index("env.events.push_robot_force.params.max_force=99.0")
        self.assertLess(i_phase, i_cli)

    def test_cli_num_envs_and_seed_override(self):
        argv = tp.build_batched_command(self.prof, 0, cli_num_envs=512, cli_seed=7)
        self.assertEqual(self._val(argv, "--num_envs"), "512")
        self.assertEqual(self._val(argv, "--seed"), "7")

    def test_global_baseline_merged_and_phase_wins(self):
        prof = tp.load_profile(write_yaml("""
            experiment_name: e
            run_dir: r
            overrides:
              env.rewards.stand_still.weight: 5.0
              env.rewards.height_penalty.weight: -15.0
            phases:
              - name: a
                iterations: 100
                batched: false
                overrides: {env.rewards.stand_still.weight: 9.0}
        """))
        argv = tp.build_batched_command(prof, 0)
        # baseline-only value present, baseline+phase value uses the PHASE value (phase wins, single entry)
        self.assertIn("env.rewards.height_penalty.weight=-15.0", argv)
        self.assertIn("env.rewards.stand_still.weight=9.0", argv)
        self.assertNotIn("env.rewards.stand_still.weight=5.0", argv)

    def _val(self, argv, flag):
        return argv[argv.index(flag) + 1]


class Monitoring(unittest.TestCase):
    """Live-graph dashboard/viewer are profile params, forwarded to train_batched.sh (which starts them itself)."""

    BASE = """
        experiment_name: e
        run_dir: r
        {extra}
        phases:
          - {{name: a, iterations: 100, batched: false}}
    """

    def _prof(self, extra=""):
        return tp.load_profile(write_yaml(self.BASE.format(extra=extra)))

    def _val(self, argv, flag):
        return argv[argv.index(flag) + 1]

    def test_defaults_dashboard_and_viewer_on(self):
        prof = self._prof()
        self.assertTrue(prof.dashboard)
        self.assertTrue(prof.viewer)
        self.assertEqual(prof.dashboard_output, "/tmp/dashboard.png")
        argv = tp.build_batched_command(prof, 0)
        self.assertNotIn("--no_dashboard", argv)
        self.assertNotIn("--no_viewer", argv)
        self.assertEqual(self._val(argv, "--dashboard_output"), "/tmp/dashboard.png")

    def test_dashboard_off_from_profile(self):
        argv = tp.build_batched_command(self._prof("dashboard: false"), 0)
        self.assertIn("--no_dashboard", argv)
        self.assertNotIn("--dashboard_output", argv)  # nothing to write when the dashboard is off

    def test_viewer_off_from_profile(self):
        argv = tp.build_batched_command(self._prof("viewer: false"), 0)
        self.assertIn("--no_viewer", argv)
        self.assertNotIn("--no_dashboard", argv)

    def test_custom_output_path(self):
        argv = tp.build_batched_command(self._prof("dashboard_output: /tmp/mine.png"), 0)
        self.assertEqual(self._val(argv, "--dashboard_output"), "/tmp/mine.png")

    def test_cli_overrides_profile(self):
        prof = self._prof("dashboard: true\n        viewer: true")
        argv = tp.build_batched_command(prof, 0, cli_dashboard=False)
        self.assertIn("--no_dashboard", argv)
        argv = tp.build_batched_command(prof, 0, cli_viewer=False, cli_dashboard_output="/tmp/x.png")
        self.assertIn("--no_viewer", argv)
        self.assertEqual(self._val(argv, "--dashboard_output"), "/tmp/x.png")
        # CLI can also turn ON what the profile turned off
        off = self._prof("dashboard: false")
        self.assertNotIn("--no_dashboard", tp.build_batched_command(off, 0, cli_dashboard=True))

    def test_non_bool_rejected(self):
        for bad in ("dashboard: yes_please", "viewer: 1", "dashboard: 'true'"):
            with self.assertRaises(tp.ProfileError, msg=bad):
                self._prof(bad)

    def test_non_string_output_rejected(self):
        with self.assertRaises(tp.ProfileError):
            self._prof("dashboard_output: 5")

    def test_cli_flags_parse(self):
        # main()'s argparse: --no_dashboard / --no_viewer / --dashboard_output are accepted and reach the builder
        self.assertEqual(tp.parse_cli(["--profile", "x", "--no_dashboard"]).dashboard, False)
        self.assertEqual(tp.parse_cli(["--profile", "x", "--no_viewer"]).viewer, False)
        self.assertIsNone(tp.parse_cli(["--profile", "x"]).dashboard)  # unset -> profile decides
        self.assertEqual(tp.parse_cli(["--profile", "x", "--dashboard_output", "/tmp/a.png"]).dashboard_output,
                         "/tmp/a.png")


class Validation(unittest.TestCase):
    def _bad(self, yaml_text, *, msg_contains=None):
        with self.assertRaises(tp.ProfileError) as cm:
            tp.load_profile(write_yaml(yaml_text))
        if msg_contains:
            self.assertIn(msg_contains, str(cm.exception).lower())

    def test_unknown_phase_key(self):
        self._bad("""
            experiment_name: e
            run_dir: r
            phases:
              - {name: a, iterations: 10, batched: false, bogus: 1}
        """, msg_contains="bogus")

    def test_missing_iterations(self):
        self._bad("""
            experiment_name: e
            run_dir: r
            phases:
              - {name: a, batched: false}
        """, msg_contains="iterations")

    def test_non_int_iterations(self):
        self._bad("""
            experiment_name: e
            run_dir: r
            phases:
              - {name: a, iterations: 1.5, batched: false}
        """)

    def test_batched_without_batch_iterations(self):
        self._bad("""
            experiment_name: e
            run_dir: r
            phases:
              - {name: a, iterations: 100, batched: true}
        """, msg_contains="batch_iterations")

    def test_batch_bigger_than_iterations(self):
        self._bad("""
            experiment_name: e
            run_dir: r
            phases:
              - {name: a, iterations: 100, batched: true, batch_iterations: 200}
        """)

    def test_empty_phases(self):
        self._bad("""
            experiment_name: e
            run_dir: r
            phases: []
        """, msg_contains="phase")

    def test_duplicate_phase_name(self):
        self._bad("""
            experiment_name: e
            run_dir: r
            phases:
              - {name: a, iterations: 10, batched: false}
              - {name: a, iterations: 10, batched: false}
        """, msg_contains="duplicate")

    def test_override_head_not_env_or_agent(self):
        self._bad("""
            experiment_name: e
            run_dir: r
            phases:
              - name: a
                iterations: 10
                batched: false
                overrides: {scene.num_envs: 10}
        """, msg_contains="env")

    def test_override_targets_a_value_that_must_stay_fixed(self):
        # What is still not per-profile: the actuator limits / armature / sim speed limit (deploy safety and hardware
        # parity depend on them), the flat obs layout deploy mirrors, and kp/kd as bare names (the real keys are
        # actuators.<group>.stiffness / damping). Each message must name the offending key.
        for bad_path, key in (
            ("env.sim.kp", "kp"),
            ("env.sim.kd", "kd"),
            ("env.scene.robot.actuators.hip_thigh.effort_limit", "effort_limit"),
            ("env.scene.robot.actuators.hip_thigh.saturation_effort", "saturation_effort"),
            ("env.scene.robot.actuators.calves.velocity_limit_sim", "velocity_limit_sim"),
            ("env.scene.robot.actuators.calves.armature", "armature"),
            ("env.observations.policy.flatten_history_dim", "flatten_history_dim"),
        ):
            with self.subTest(bad_path=bad_path):
                self._bad(f"""
                    experiment_name: e
                    run_dir: r
                    phases:
                      - name: a
                        iterations: 10
                        batched: false
                        overrides: {{{bad_path}: 1.0}}
                """, msg_contains=key)

    def test_the_domain_randomisation_armature_range_is_still_allowed(self):
        # "armature" the ACTUATOR constant is fixed; the DR band under events.joint_armature is a normal override
        tp.load_profile(write_yaml("""
            experiment_name: e
            run_dir: r
            phases:
              - name: a
                iterations: 10
                batched: false
                overrides: {env.events.joint_armature.params.armature_distribution_params: [0.75, 1.5]}
        """))


def _arch_profile(lines):
    """Load a one-phase profile whose phase overrides are ``lines`` (each a 'dotted.key: value' string)."""
    body = "".join(f"      {ln}\n" for ln in lines)
    text = (
        "experiment_name: e\nrun_dir: r\nphases:\n"
        "  - name: a\n    iterations: 10\n    batched: false\n    overrides:\n" + body
    )
    path = write_yaml(text)
    return tp.load_profile(path)


class ArchitectureIsFixedAcrossPhases(unittest.TestCase):
    """Phases chain by resume from the previous phase's checkpoint, so a phase that changes the network input or the
    actuator gains would try to load weights of the wrong shape (or silently train at other gains)."""

    def _profile(self, phase_b_lines):
        body = "".join(f"          {ln}\n" for ln in phase_b_lines)
        return write_yaml(
            "experiment_name: e\nrun_dir: r\n"
            "overrides:\n  env.observations.policy.history_length: 1\n  env.observations.critic.history_length: 1\n"
            "phases:\n"
            "  - {name: a, iterations: 10, batched: false}\n"
            "  - name: b\n    iterations: 10\n    batched: false\n    overrides:\n" + body
        )

    def test_a_phase_may_change_rewards_and_other_non_architecture_values(self):
        tp.load_profile(self._profile(["env.rewards.track_lin_vel_xy_exp.weight: 9.0",
                                       "env.observations.policy.joint_vel.params.noise_amp: 0.3"]))

    def test_a_phase_that_changes_the_history_length_is_rejected(self):
        with self.assertRaises(tp.ProfileError) as cm:
            tp.load_profile(self._profile(["env.observations.policy.history_length: 6",
                                           "env.observations.critic.history_length: 6"]))
        msg = str(cm.exception)
        self.assertIn("history_length", msg)
        self.assertIn("'b'", msg)

    def test_a_phase_that_changes_a_gain_is_rejected(self):
        with self.assertRaises(tp.ProfileError) as cm:
            tp.load_profile(self._profile([
                "env.scene.robot.actuators.hip_thigh.stiffness: 50.0",
                "env.scene.robot.actuators.calves.stiffness: 50.0",
            ]))
        self.assertIn("stiffness", str(cm.exception))

    def test_a_phase_that_only_repeats_the_architecture_is_fine(self):
        tp.load_profile(self._profile(["env.observations.policy.history_length: 1",
                                       "env.observations.critic.history_length: 1"]))

    def test_a_phase_that_changes_what_the_critic_reads_is_rejected(self):
        """The critic's input width is part of the checkpoint, so every phase must read the same observation groups."""
        with self.assertRaises(tp.ProfileError) as cm:
            tp.load_profile(self._profile(["agent.obs_groups.critic: [critic, terrain]"]))
        self.assertIn("obs_groups", str(cm.exception))

    def test_the_critic_groups_may_be_set_for_every_phase_and_are_not_forwarded_to_play(self):
        path = write_yaml(
            "experiment_name: e\nrun_dir: r\n"
            "overrides:\n  agent.obs_groups.critic: [critic, terrain]\n  env.observations.policy.history_length: 1\n"
            "  env.observations.critic.history_length: 1\n"
            "phases:\n  - {name: a, iterations: 10, batched: false}\n  - {name: b, iterations: 10, batched: false}\n"
        )
        profile = tp.load_profile(path)
        self.assertIn("agent.obs_groups.critic=[critic,terrain]", tp.format_overrides(tp.effective_overrides(profile, 0)))
        self.assertNotIn("agent.obs_groups.critic", tp.arch_overrides(profile, 0))  # play and sim2sim never use the critic


class EffectiveOverrides(unittest.TestCase):
    """The merged Hydra overrides a phase runs with: what build_batched_command emits and what the Isaac tests apply."""

    PATH = None

    def setUp(self):
        self.prof = tp.load_profile(write_yaml("""
            experiment_name: e
            run_dir: r
            overrides:
              env.rewards.foot_sliding.weight: -1.0
              env.observations.policy.joint_vel.params: {noise_amp: 1.5, cutoff_hz: 0.0}
              env.commands.base_velocity.ranges.ang_pos_x: [-0.3, 0.3]
              env.curriculum.difficulty.params.step: 0.05
            phases:
              - name: a
                iterations: 10
                batched: false
              - name: b
                iterations: 10
                batched: false
                overrides:
                  env.rewards.foot_sliding.weight: -3.0
                  env.events.push_robot.params.max_velocity: 0.5
        """))

    def test_global_overrides_apply_to_a_phase_without_its_own(self):
        self.assertEqual(tp.effective_overrides(self.prof, 0)["env.rewards.foot_sliding.weight"], -1.0)

    def test_a_phase_value_wins_over_the_global_one_and_adds_its_own(self):
        eff = tp.effective_overrides(self.prof, 1)
        self.assertEqual(eff["env.rewards.foot_sliding.weight"], -3.0)
        self.assertEqual(eff["env.events.push_robot.params.max_velocity"], 0.5)
        self.assertNotIn("env.events.push_robot.params.max_velocity", tp.effective_overrides(self.prof, 0))

    def test_nested_mappings_are_flattened_to_dotted_keys(self):
        eff = tp.effective_overrides(self.prof, 0)
        self.assertEqual(eff["env.observations.policy.joint_vel.params.noise_amp"], 1.5)
        self.assertEqual(eff["env.observations.policy.joint_vel.params.cutoff_hz"], 0.0)

    def test_format_is_sorted_hydra_syntax(self):
        out = tp.format_overrides(tp.effective_overrides(self.prof, 0))
        self.assertEqual(out, sorted(out))
        self.assertIn("env.commands.base_velocity.ranges.ang_pos_x=[-0.3,0.3]", out)
        self.assertIn("env.observations.policy.joint_vel.params.cutoff_hz=0.0", out)

    def test_the_command_carries_exactly_the_effective_overrides(self):
        for i in (0, 1):
            argv = tp.build_batched_command(self.prof, i)
            self.assertEqual(argv[-len(tp.format_overrides(tp.effective_overrides(self.prof, i))):],
                             tp.format_overrides(tp.effective_overrides(self.prof, i)))


class PrintOverridesCli(unittest.TestCase):
    """`train_profile.py --print_overrides` emits the Hydra arguments of a phase for other tools (play / sim2sim eval) so
    they build the same environment the policy trained in, without launching anything."""

    PATH = None

    def setUp(self):
        self.path = write_yaml("""
            experiment_name: e
            run_dir: r
            overrides:
              env.observations.policy.history_length: 1
              env.observations.critic.history_length: 1
              env.rewards.foot_sliding.weight: -1.0
            phases:
              - name: a
                iterations: 10
                batched: false
              - name: b
                iterations: 10
                batched: false
                overrides:
                  env.rewards.foot_sliding.weight: -3.0
        """)

    def _run(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = tp.main(["--profile", self.path, *argv])
        return rc, buf.getvalue()

    def test_prints_every_override_of_the_last_phase_by_default(self):
        rc, out = self._run("--print_overrides")
        self.assertEqual(rc, 0)
        self.assertEqual(
            out.split(),
            ["env.observations.critic.history_length=1", "env.observations.policy.history_length=1",
             "env.rewards.foot_sliding.weight=-3.0"],
        )

    def test_a_phase_can_be_chosen(self):
        _, out = self._run("--print_overrides", "--phase", "1")
        self.assertIn("env.rewards.foot_sliding.weight=-1.0", out.split())

    def test_arch_only_drops_rewards_and_events(self):
        _, out = self._run("--print_overrides", "--arch_only")
        self.assertEqual(
            out.split(), ["env.observations.critic.history_length=1", "env.observations.policy.history_length=1"]
        )

    def test_nothing_is_launched_and_no_banner_is_printed(self):
        _, out = self._run("--print_overrides")
        self.assertNotIn("===", out)  # machine-readable: only arguments, one line

    def test_a_phase_out_of_range_is_an_error(self):
        with self.assertRaises(SystemExit):
            self._run("--print_overrides", "--phase", "9")


class ArchitectureOverrides(unittest.TestCase):
    """The profile is the configuration: it may set the observation history and the actuator gains, and the code
    resolves them at training time (they used to be rejected as 'baked in', so a profile could only comment them)."""

    HIST = ["env.observations.policy.history_length: 1", "env.observations.critic.history_length: 1"]
    GAINS = [
        "env.scene.robot.actuators.hip_thigh.stiffness: 40.0",
        "env.scene.robot.actuators.calves.stiffness: 40.0",
        "env.scene.robot.actuators.hip_thigh.damping: 0.8",
        "env.scene.robot.actuators.calves.damping: 0.8",
    ]

    def test_history_length_is_accepted_and_reaches_the_command(self):
        prof = _arch_profile(self.HIST)
        argv = tp.build_batched_command(prof, 0)
        self.assertIn("env.observations.policy.history_length=1", argv)
        self.assertIn("env.observations.critic.history_length=1", argv)

    def test_actuator_gains_are_accepted_and_reach_the_command(self):
        prof = _arch_profile(self.GAINS)
        argv = tp.build_batched_command(prof, 0)
        for group in ("hip_thigh", "calves"):
            self.assertIn(f"env.scene.robot.actuators.{group}.stiffness=40.0", argv)
            self.assertIn(f"env.scene.robot.actuators.{group}.damping=0.8", argv)

    def test_history_must_be_set_on_both_observation_groups(self):
        for only in ("policy", "critic"):
            with self.subTest(only=only):
                with self.assertRaises(tp.ProfileError) as cm:
                    _arch_profile([f"env.observations.{only}.history_length: 1"])
                self.assertIn("history_length", str(cm.exception))
                self.assertIn("policy", str(cm.exception))
                self.assertIn("critic", str(cm.exception))

    def test_a_gain_must_be_set_on_both_actuator_groups(self):
        for line in (
            "env.scene.robot.actuators.hip_thigh.stiffness: 40.0",
            "env.scene.robot.actuators.calves.damping: 0.8",
        ):
            with self.subTest(line=line):
                with self.assertRaises(tp.ProfileError) as cm:
                    _arch_profile([line])
                self.assertIn("hip_thigh", str(cm.exception))
                self.assertIn("calves", str(cm.exception))

    def test_the_two_halves_may_come_from_global_and_phase_overrides(self):
        path = write_yaml("""
            experiment_name: e
            run_dir: r
            overrides:
              env.observations.policy.history_length: 1
            phases:
              - name: a
                iterations: 10
                batched: false
                overrides:
                  env.observations.critic.history_length: 1
        """)
        tp.load_profile(path)  # the effective config of the phase has both: no error

    def test_arch_overrides_returns_only_the_architecture_subset(self):
        path = write_yaml("""
            experiment_name: e
            run_dir: r
            overrides:
              env.rewards.foot_sliding.weight: -1.0
              env.events.push_robot.params.max_velocity: 0.5
              env.commands.base_velocity.rel_standing_envs: 0.2
              env.commands.base_velocity.ranges.height: [0.337, 0.337]
              env.observations.policy.history_length: 1
              env.observations.critic.history_length: 1
              env.observations.policy.velocity_commands.params.command_dim: 5
              env.observations.policy.joint_vel.params.noise_amp: 1.5
              env.scene.robot.actuators.hip_thigh.stiffness: 40.0
              env.scene.robot.actuators.calves.stiffness: 40.0
            phases:
              - name: a
                iterations: 10
                batched: false
                overrides:
                  env.observations.policy.joint_vel.params.noise_amp: 0.9
                  env.rewards.track_ang_vel_z_exp.weight: 3.2
        """)
        prof = tp.load_profile(path)
        arch = tp.arch_overrides(prof, 0)
        self.assertEqual(
            arch,
            {
                "env.commands.base_velocity.ranges.height": [0.337, 0.337],
                "env.observations.policy.history_length": 1,
                "env.observations.critic.history_length": 1,
                "env.observations.policy.velocity_commands.params.command_dim": 5,
                # joint_vel noise_amp (1.5 globally, 0.9 in the phase) is training-time randomisation, not architecture:
                # the PLAY config turns it off and forwarding it would turn it back on, so it is NOT in this subset
                "env.scene.robot.actuators.hip_thigh.stiffness": 40.0,
                "env.scene.robot.actuators.calves.stiffness": 40.0,
            },
        )

    def test_depth_noise_may_differ_per_phase_and_is_not_architecture(self):
        # phase 1 trains on ideal depth, phase 2 on the realistic camera model: env.depth.add_noise is training-time randomisation
        # (the PLAY config turns it off), so it must not trip the "architecture is constant" check nor reach play / sim2sim
        path = write_yaml("""
            experiment_name: e
            run_dir: r
            perception: {sensor: d435_front, backend: raycast}
            overrides:
              env.depth.add_noise: false
            phases:
              - name: ideal
                iterations: 10
                batched: false
                overrides: {}
              - name: realistic
                iterations: 10
                batched: false
                overrides:
                  env.depth.add_noise: true
        """)
        prof = tp.load_profile(path)
        self.assertEqual(tp.effective_overrides(prof, 0)["env.depth.add_noise"], False)
        self.assertEqual(tp.effective_overrides(prof, 1)["env.depth.add_noise"], True)
        for i in (0, 1):
            self.assertNotIn("env.depth.add_noise", tp.arch_overrides(prof, i))

    def test_training_noise_is_never_part_of_the_architecture(self):
        # play / sim2sim evaluate without observation noise; the arch overrides they receive must not re-enable it
        for name in sorted(os.listdir(PROFILES)):
            if not name.endswith(".yaml"):
                continue
            prof = tp.load_profile(os.path.join(PROFILES, name))
            for i in range(len(prof.phases)):
                noisy = [k for k in tp.arch_overrides(prof, i) if k.endswith(".noise_amp") or ".noise" in k]
                self.assertEqual(noisy, [], f"{name} phase {i + 1}")

    def test_the_filter_cutoff_still_is_architecture(self):
        # unlike the noise, the EMA cutoff changes what the network sees at deploy too (deploy's joint_vel_filter_hz)
        path = write_yaml("""
            experiment_name: e
            run_dir: r
            phases:
              - name: a
                iterations: 10
                batched: false
                overrides:
                  env.observations.policy.joint_vel.params.cutoff_hz: 0.0
                  env.observations.policy.joint_vel.params.noise_amp: 1.5
        """)
        arch = tp.arch_overrides(tp.load_profile(path), 0)
        self.assertEqual(arch, {"env.observations.policy.joint_vel.params.cutoff_hz": 0.0})

    def test_arch_overrides_can_be_printed_as_hydra_arguments(self):
        prof = _arch_profile(self.HIST)
        self.assertEqual(
            tp.format_overrides(tp.arch_overrides(prof, 0)),
            ["env.observations.critic.history_length=1", "env.observations.policy.history_length=1"],
        )


class NumPhases(unittest.TestCase):
    """Top-level `num_phases` must be present and equal the number of entries under `phases:`."""

    BODY = """
        experiment_name: e
        run_dir: r
        {num}
        phases:
          - {{name: a, iterations: 10, batched: false}}
          - {{name: b, iterations: 20, batched: false}}
    """

    def _load(self, num_line):
        return tp.load_profile(write_yaml(self.BODY.format(num=num_line), auto_num_phases=False))

    def test_matching_count_loads(self):
        prof = self._load("num_phases: 2")
        self.assertEqual(prof.num_phases, 2)
        self.assertEqual(len(prof.phases), 2)

    def test_missing_is_an_error_that_says_what_to_add(self):
        with self.assertRaises(tp.ProfileError) as cm:
            self._load("")
        self.assertIn("num_phases", str(cm.exception))
        self.assertIn("num_phases: 2", str(cm.exception))

    def test_mismatch_names_both_numbers(self):
        with self.assertRaises(tp.ProfileError) as cm:
            self._load("num_phases: 3")
        msg = str(cm.exception)
        self.assertIn("num_phases: 3", msg)
        self.assertIn("2 phase(s)", msg)

    def test_non_positive_or_non_int_rejected(self):
        for bad in ("0", "-1", "2.0", "'2'", "true"):
            with self.assertRaises(tp.ProfileError, msg=bad):
                self._load(f"num_phases: {bad}")

    def test_cli_num_phases_runs_only_the_first_k(self):
        path = write_yaml(self.BODY.format(num="num_phases: 2"), auto_num_phases=False)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = tp.main(["--profile", path, "--dry_run", "--num_phases", "1"])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("phase 1/1: a", text)
        self.assertNotIn(": b", text)

    def test_cli_num_phases_out_of_range_rejected(self):
        path = write_yaml(self.BODY.format(num="num_phases: 2"), auto_num_phases=False)
        for bad in ("0", "3"):
            with self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(io.StringIO()):
                    tp.main(["--profile", path, "--dry_run", "--num_phases", bad])

    def test_start_phase_beyond_the_last_phase_is_rejected(self):
        path = write_yaml(self.BODY.format(num="num_phases: 2"), auto_num_phases=False)
        for bad in ("3", "9"):
            err = io.StringIO()
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(err):
                tp.main(["--profile", path, "--dry_run", "--start_phase", bad])
            self.assertIn("beyond the last phase", err.getvalue())

    def test_start_phase_at_the_last_phase_runs_only_it(self):
        path = write_yaml(self.BODY.format(num="num_phases: 2"), auto_num_phases=False)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(tp.main(["--profile", path, "--dry_run", "--start_phase", "2"]), 0)
        self.assertIn("phase 2/2: b", out.getvalue())
        self.assertNotIn("phase 1/2", out.getvalue())

    def test_cli_num_phases_keeps_cumulative_iterations_of_kept_phases(self):
        prof = tp.load_profile(write_yaml(self.BODY.format(num="num_phases: 2"), auto_num_phases=False))
        self.assertEqual(tp.phase_boundaries(prof)[0], (0, 10))


class RunSettings(unittest.TestCase):
    """headless / rendering_mode / livestream / max_fails: profile keys, CLI beats profile, defaults unchanged."""

    BASE = """
        experiment_name: e
        run_dir: r
        {extra}
        phases:
          - {{name: a, iterations: 10, batched: false}}
    """

    def _argv(self, extra="", **cli):
        extra = extra.replace("\n", "\n        ")  # continuation lines must match BASE's indentation
        prof = tp.load_profile(write_yaml(self.BASE.format(extra=extra)))
        return tp.build_batched_command(prof, 0, **cli)

    def test_defaults_are_headless_and_add_nothing_else(self):
        argv = self._argv()
        self.assertIn("--headless", argv)
        for flag in ("--gui", "--rendering_mode", "--livestream", "--max_fails"):
            self.assertNotIn(flag, argv)

    def test_profile_keys_reach_the_command(self):
        argv = self._argv("headless: false\nrendering_mode: performance\nlivestream: 2\nmax_fails: 5")
        self.assertIn("--gui", argv)
        self.assertNotIn("--headless", argv)
        self.assertEqual(argv[argv.index("--rendering_mode") + 1], "performance")
        self.assertEqual(argv[argv.index("--livestream") + 1], "2")
        self.assertEqual(argv[argv.index("--max_fails") + 1], "5")

    def test_cli_beats_profile(self):
        argv = self._argv("rendering_mode: performance\nlivestream: 1", cli_rendering_mode="quality",
                          cli_livestream=2, cli_headless=False)
        self.assertEqual(argv[argv.index("--rendering_mode") + 1], "quality")
        self.assertEqual(argv[argv.index("--livestream") + 1], "2")
        self.assertIn("--gui", argv)

    def test_invalid_values_rejected(self):
        for extra in ("rendering_mode: ultra", "livestream: 3", "headless: 1", "max_fails: 0"):
            with self.assertRaises(tp.ProfileError, msg=extra):
                tp.load_profile(write_yaml(self.BASE.format(extra=extra)))

    def test_cli_flags_parse(self):
        args = tp.parse_cli(["--profile", "x", "--num_phases", "1", "--rendering_mode", "balanced", "--livestream", "2"])
        self.assertEqual((args.num_phases, args.rendering_mode, args.livestream), (1, "balanced", 2))


class ProbeSetting(unittest.TestCase):
    """`probe: {every: N}` turns the network probe (src/training/network_probe.py) on; absent = off and nothing is emitted."""

    BASE = RunSettings.BASE

    def _argv(self, extra="", **cli):
        extra = extra.replace("\n", "\n        ")
        prof = tp.load_profile(write_yaml(self.BASE.format(extra=extra)))
        return tp.build_batched_command(prof, 0, **cli)

    def test_off_by_default_emits_nothing(self):
        self.assertFalse([a for a in self._argv() if a.startswith("--probe_every")])

    def test_the_profile_key_reaches_the_command(self):
        self.assertIn("--probe_every=25", self._argv("probe: {every: 25}"))

    def test_cli_beats_profile(self):
        self.assertIn("--probe_every=5", self._argv("probe: {every: 25}", cli_probe_every=5))
        self.assertIn("--probe_every=5", self._argv(cli_probe_every=5))

    def test_invalid_values_rejected(self):
        for extra in ("probe: {every: 0}", "probe: {every: x}", "probe: {interval: 5}", "probe: 25", "probe: {}"):
            with self.assertRaises(tp.ProfileError, msg=extra):
                tp.load_profile(write_yaml(self.BASE.format(extra=extra)))

    def test_cli_flag_parses(self):
        self.assertEqual(tp.parse_cli(["--profile", "x", "--probe_every", "10"]).probe_every, 10)


class WarmStartSetting(unittest.TestCase):
    """`warm_start: {checkpoint, difficulty_scale?, freeze_actor_iterations?}` starts a fresh run from a trained parent (agents/warm_start.py)."""

    BASE = RunSettings.BASE

    def setUp(self):
        fd, self.ckpt = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        self.addCleanup(os.remove, self.ckpt)

    def _prof(self, extra=""):
        extra = extra.replace("\n", "\n        ")
        return tp.load_profile(write_yaml(self.BASE.format(extra=extra)))

    def _argv(self, extra="", phase=0):
        return tp.build_batched_command(self._prof(extra), phase)

    def test_off_by_default_emits_nothing(self):
        self.assertIsNone(self._prof().warm_start)
        self.assertFalse([a for a in self._argv() if a.startswith("--warm_start")])

    def test_the_key_reaches_the_command_with_its_options(self):
        argv = self._argv(f"warm_start: {{checkpoint: {self.ckpt}, difficulty_scale: 0.25, freeze_actor_iterations: 300}}")
        self.assertIn(f"--warm_start={self.ckpt}", argv)
        self.assertIn("--warm_start_difficulty=0.25", argv)
        self.assertIn("--warm_start_freeze_iterations=300", argv)

    def test_only_the_checkpoint_is_required(self):
        argv = self._argv(f"warm_start: {{checkpoint: {self.ckpt}}}")
        self.assertIn(f"--warm_start={self.ckpt}", argv)
        self.assertFalse([a for a in argv if a.startswith(("--warm_start_difficulty", "--warm_start_freeze"))])

    def test_a_relative_path_is_resolved_against_the_repo_root(self):
        prof = self._prof("warm_start: {checkpoint: models/11_18_26_iter4_realistic/model_24999.pt}")
        self.assertTrue(os.path.isabs(prof.warm_start["checkpoint"]) or prof.warm_start["checkpoint"].startswith("models/"))
        self.assertIn("--warm_start=models/11_18_26_iter4_realistic/model_24999.pt", tp.build_batched_command(prof, 0))

    def test_every_phase_gets_it_and_train_py_ignores_it_on_a_resume(self):
        text = self.BASE.format(extra=f"warm_start: {{checkpoint: {self.ckpt}}}").replace(
            "phases:\n", "phases:\n          - {name: b, iterations: 5, batched: false}\n", 1)
        prof = tp.load_profile(write_yaml(text.replace("num_phases: 1", "")))
        self.assertTrue(all(f"--warm_start={self.ckpt}" in tp.build_batched_command(prof, i) for i in range(len(prof.phases))))

    def test_invalid_blocks_are_rejected(self):
        for extra in ("warm_start: 5", "warm_start: {}", "warm_start: {checkpoint: /no/such/file.pt}",
                      f"warm_start: {{checkpoint: {self.ckpt}, difficulty_scale: 1.5}}",
                      f"warm_start: {{checkpoint: {self.ckpt}, difficulty_scale: x}}",
                      f"warm_start: {{checkpoint: {self.ckpt}, freeze_actor_iterations: 0}}",
                      f"warm_start: {{checkpoint: {self.ckpt}, freeze_actor_iterations: 2.5}}",
                      f"warm_start: {{checkpoint: {self.ckpt}, surprise: 1}}"):
            with self.assertRaises(tp.ProfileError, msg=extra):
                self._prof(extra)


class ShippedProfilesDryRun(unittest.TestCase):
    """The shipped example profile assembles one command per phase without launching anything."""

    def test_example_profile(self):
        root = os.path.join(os.path.dirname(__file__), "..", "profiles", "example.yaml")
        if not os.path.exists(root):
            self.skipTest("src/training/profiles/example.yaml not present yet")
        prof = tp.load_profile(root)
        cmds = [tp.build_batched_command(prof, i) for i in range(len(prof.phases))]
        self.assertEqual(len(cmds), len(prof.phases))
        for argv in cmds:
            self.assertIn("src/training/train_batched.sh", " ".join(argv))

    def test_every_shipped_profile_declares_a_matching_num_phases(self):
        profiles = os.path.join(os.path.dirname(__file__), "..", "profiles")
        names = [f for f in os.listdir(profiles) if f.endswith(".yaml")]
        self.assertGreaterEqual(len(names), 5)
        for name in names:
            prof = tp.load_profile(os.path.join(profiles, name))  # raises if num_phases != len(phases)
            self.assertEqual(prof.num_phases, len(prof.phases), name)

    def test_single_phase_profile_is_one_command_from_scratch(self):
        path = os.path.join(os.path.dirname(__file__), "..", "profiles", "obs_stacking_with_height_single_phase.yaml")
        prof = tp.load_profile(path)
        self.assertEqual(prof.num_phases, 1)
        argv = tp.build_batched_command(prof, 0)
        self.assertEqual(argv[argv.index("--total_iterations") + 1], "25000")
        self.assertEqual(argv[argv.index("--batch_iterations") + 1], "2000")

    def test_single_phase_profile_shares_the_two_phase_baseline(self):
        profiles = os.path.join(os.path.dirname(__file__), "..", "profiles")
        two = tp.load_profile(os.path.join(profiles, "obs_stacking_with_height.yaml"))
        one = tp.load_profile(os.path.join(profiles, "obs_stacking_with_height_single_phase.yaml"))
        self.assertEqual(one.overrides, two.overrides, "keep the single-phase baseline in sync with the two-phase one")
        self.assertEqual((one.task, one.num_envs, one.seed), (two.task, two.num_envs, two.seed))
        # the single phase must not add overrides of its own: the baseline is already the full realistic setting
        self.assertEqual(one.phases[0].overrides, two.phases[-1].overrides)
        self.assertNotEqual(one.experiment_name, two.experiment_name)



PROFILES = os.path.join(os.path.dirname(__file__), "..", "profiles")


def _shipped_arch(name, phase=-1):
    prof = tp.load_profile(os.path.join(PROFILES, f"{name}.yaml"))
    return tp.arch_overrides(prof, phase)


class ShippedProfilesStateTheirArchitecture(unittest.TestCase):
    """Each profile must say what network input and gains it trains, instead of relying on the code default."""

    def test_iter4_realistic_is_single_frame_kp40(self):
        arch = _shipped_arch("iter4_realistic")
        self.assertIn(arch["env.observations.policy.history_length"], (0, 1))
        self.assertEqual(arch["env.observations.critic.history_length"], arch["env.observations.policy.history_length"])
        for group in ("hip_thigh", "calves"):
            self.assertEqual(arch[f"env.scene.robot.actuators.{group}.stiffness"], 40.0)
            self.assertEqual(arch[f"env.scene.robot.actuators.{group}.damping"], 0.8)
        # 5 command columns in the observation (no height) -> 47 per frame
        self.assertEqual(arch["env.observations.policy.velocity_commands.params.command_dim"], 5)
        self.assertEqual(arch["env.observations.critic.velocity_commands.params.command_dim"], 5)
        self.assertEqual(arch["env.commands.base_velocity.ranges.height"], [0.337, 0.337])
        # no low-pass on joint velocity (the old 1.5 noise is training randomisation: see test_profile_isaac.py)
        self.assertEqual(arch["env.observations.policy.joint_vel.params.cutoff_hz"], 0.0)
        eff = tp.effective_overrides(tp.load_profile(os.path.join(PROFILES, "iter4_realistic.yaml")), -1)
        self.assertEqual(eff["env.observations.policy.joint_vel.params.noise_amp"], 1.5)

    def test_obs_stacking_profiles_are_six_frames_kp50(self):
        for name in ("obs_stacking_with_height", "obs_stacking_with_height_single_phase"):
            with self.subTest(profile=name):
                arch = _shipped_arch(name)
                self.assertEqual(arch["env.observations.policy.history_length"], 6)
                self.assertEqual(arch["env.observations.critic.history_length"], 6)
                for group in ("hip_thigh", "calves"):
                    self.assertEqual(arch[f"env.scene.robot.actuators.{group}.stiffness"], 50.0)
                    self.assertEqual(arch[f"env.scene.robot.actuators.{group}.damping"], 1.0)
                self.assertEqual(arch["env.observations.policy.velocity_commands.params.command_dim"], 6)

    def test_iter5_gait_yaw_keeps_the_iter4_architecture(self):
        iter4, iter5 = _shipped_arch("iter4_realistic"), _shipped_arch("iter5_gait_yaw")
        for key, value in iter4.items():
            self.assertEqual(iter5.get(key), value, key)

    def test_every_shipped_profile_keeps_one_architecture_through_all_phases(self):
        for name in sorted(os.listdir(PROFILES)):
            if name.endswith(".yaml"):
                prof = tp.load_profile(os.path.join(PROFILES, name))
                archs = [tp.arch_overrides(prof, i) for i in range(len(prof.phases))]
                self.assertTrue(all(a == archs[0] for a in archs), name)

    def test_iter5_third_phase_raises_the_tight_linear_tracking_weight_and_nothing_else(self):
        prof = tp.load_profile(os.path.join(PROFILES, "iter5_gait_yaw.yaml"))
        self.assertEqual(prof.num_phases, 3)
        self.assertEqual([p.name for p in prof.phases], ["iter4_base", "gait_yaw", "lin_tight"])
        self.assertEqual(tp.phase_boundaries(prof), [(0, 25000), (25000, 30000), (30000, 33000)])
        gait, lin = tp.effective_overrides(prof, 1), tp.effective_overrides(prof, 2)
        # phases do not inherit from each other: phase 3 must still carry every foot/yaw change of phase 2
        changed = {k for k in set(gait) | set(lin) if gait.get(k) != lin.get(k)}
        self.assertEqual(changed, {"env.rewards.track_lin_vel_xy_exp.weight"})
        self.assertEqual(lin["env.rewards.track_lin_vel_xy_exp.weight"], 9.0)
        self.assertEqual(gait["env.rewards.track_lin_vel_xy_exp.weight"], 6.0)  # phase 2 keeps iter4's weight
        self.assertEqual(lin["env.rewards.track_lin_vel_xy_broad.weight"], 4.0)  # only the narrow band moves

    def test_iter5_third_phase_is_one_command_from_the_phase_two_checkpoint(self):
        prof = tp.load_profile(os.path.join(PROFILES, "iter5_gait_yaw.yaml"))
        argv = tp.build_batched_command(prof, 2)
        self.assertEqual(argv[argv.index("--total_iterations") + 1], "33000")
        self.assertEqual(argv[argv.index("--batch_iterations") + 1], "1000")
        self.assertIn("env.rewards.track_lin_vel_xy_exp.weight=9.0", argv)
        self.assertIn("env.rewards.foot_swing_clearance.weight=-3.0", argv)  # phase-2 changes carried over

    def test_no_shipped_profile_uses_the_removed_mass_key(self):
        # randomize_base_mass_curriculum takes max_abs_kg; mass_distribution_params no longer exists on the config
        stale = []
        for name in sorted(os.listdir(PROFILES)):
            if name.endswith(".yaml"):
                with open(os.path.join(PROFILES, name)) as f:
                    if "mass_distribution_params:" in f.read():
                        stale.append(name)
        self.assertEqual(stale, [], "profiles still using env.events.robot_mass.params.mass_distribution_params")


if __name__ == "__main__":
    unittest.main()


class TerrainPerPhase(unittest.TestCase):
    """`terrain:` (top level = default for every phase, per phase = that phase's own) links a terrain file to a phase.

    It becomes the `env.terrain_config=<file>` override of that phase. A bare name is a file in
    src/env/quadruped_go2_locomotion/terrains/, anything else is a path from the repo root (or absolute)."""

    ROUGH = "task: Quadruped-Locomotion-Go2-Rough"

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)

    def terrain_file(self, name="t", rows=10, columns=20, size_m=8.0, resolution_m=0.05):
        path = os.path.join(self.dir, f"{name}.yaml")
        with open(path, "w") as fh:
            fh.write(f"tile: {{size_m: {size_m}, resolution_m: {resolution_m}, rows: {rows}, columns: {columns}}}\ntypes: {{}}\n")
        return path

    def prof(self, top="", phase_a="", phase_b="", task=ROUGH):
        text = f"""
            experiment_name: e
            run_dir: r
            {task}
            {top}
            phases:
              - {{name: a, iterations: 10, batched: false{phase_a}}}
              - {{name: b, iterations: 10, batched: false{phase_b}}}
        """
        return tp.load_profile(write_yaml(text))

    def terrain_arg(self, prof, phase):
        found = [a for a in tp.build_batched_command(prof, phase) if a.startswith("env.terrain_config=")]
        return found[0].split("=", 1)[1] if found else None

    def test_nothing_is_emitted_when_no_terrain_is_linked(self):
        prof = self.prof()
        self.assertIsNone(self.terrain_arg(prof, 0))
        self.assertIsNone(self.terrain_arg(prof, 1))

    def test_each_phase_gets_its_own_file(self):
        a, b = self.terrain_file("easy"), self.terrain_file("full")
        prof = self.prof(phase_a=f", terrain: {a}", phase_b=f", terrain: {b}")
        self.assertEqual(self.terrain_arg(prof, 0), a)
        self.assertEqual(self.terrain_arg(prof, 1), b)

    def test_a_top_level_terrain_is_the_default_and_a_phase_wins(self):
        a, b = self.terrain_file("default"), self.terrain_file("own")
        prof = self.prof(top=f"terrain: {a}", phase_b=f", terrain: {b}")
        self.assertEqual(self.terrain_arg(prof, 0), a)
        self.assertEqual(self.terrain_arg(prof, 1), b)

    def test_a_bare_name_is_a_file_in_the_terrains_folder(self):
        prof = self.prof(phase_a=", terrain: flat", phase_b=", terrain: terrain")
        self.assertTrue(self.terrain_arg(prof, 0).endswith("terrains/flat.yaml"))
        self.assertTrue(self.terrain_arg(prof, 1).endswith("terrains/terrain.yaml"))
        self.assertTrue(os.path.isfile(os.path.join(tp.REPO_ROOT, self.terrain_arg(prof, 0))))

    def test_a_repo_relative_path_is_kept_as_given(self):
        prof = self.prof(phase_a=", terrain: src/env/quadruped_go2_locomotion/terrains/flat.yaml")
        self.assertEqual(self.terrain_arg(prof, 0), "src/env/quadruped_go2_locomotion/terrains/flat.yaml")

    def test_a_missing_file_is_refused_with_its_name(self):
        for ref in ("no_such_terrain", "nowhere/at_all.yaml"):
            with self.assertRaisesRegex(tp.ProfileError, "terrain.*no_such_terrain|terrain.*at_all"):
                self.prof(phase_a=f", terrain: {ref}")

    def test_it_needs_a_rough_task(self):
        a = self.terrain_file()
        with self.assertRaisesRegex(tp.ProfileError, "Rough"):
            self.prof(phase_a=f", terrain: {a}", task="task: Quadruped-Locomotion-Go2")

    def test_it_cannot_be_given_twice(self):
        a = self.terrain_file()
        with self.assertRaisesRegex(tp.ProfileError, "env.terrain_config"):
            self.prof(top="overrides: {env.terrain_config: x.yaml}", phase_a=f", terrain: {a}")

    def test_the_grid_must_be_the_same_in_every_phase(self):
        # terrain levels are saved per env and resumed across phases: rows, columns, tile size and resolution cannot change
        for field, value in (("rows", 8), ("columns", 16), ("size_m", 6.0), ("resolution_m", 0.1)):
            a, b = self.terrain_file("a"), self.terrain_file("b", **{field: value})
            with self.assertRaisesRegex(tp.ProfileError, field):
                self.prof(phase_a=f", terrain: {a}", phase_b=f", terrain: {b}")

    def test_a_phase_without_a_terrain_counts_as_the_default_grid(self):
        odd = self.terrain_file("odd", rows=7)
        with self.assertRaisesRegex(tp.ProfileError, "rows"):
            self.prof(phase_a=f", terrain: {odd}")  # phase b has none: the env default is 10 rows

    def test_the_mix_may_change_between_phases(self):
        a, b = self.terrain_file("a"), self.terrain_file("b")
        with open(b, "a") as fh:
            fh.write("curriculum: {start_row: 1}\n")
        self.prof(phase_a=f", terrain: {a}", phase_b=f", terrain: {b}")  # no error

    def test_a_terrain_is_not_architecture(self):
        a, b = self.terrain_file("a"), self.terrain_file("b")
        prof = self.prof(phase_a=f", terrain: {a}", phase_b=f", terrain: {b}")
        for i in (0, 1):
            self.assertNotIn("env.terrain_config", tp.arch_overrides(prof, i))
