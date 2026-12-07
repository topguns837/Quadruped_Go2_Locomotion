# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Checkpoint routing for play / eval (src/common/model_paths.py), on throwaway repo trees. Stdlib only."""

import argparse
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import model_paths as mp  # noqa: E402


class RepoCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.realpath(tmp.name)

    def put(self, rel: str, content: str = "weights", mtime: float | None = None) -> str:
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(content)
        if mtime is not None:
            os.utime(path, (mtime, mtime))
        return path

    def resolve(self, spec=None, **kwargs):
        kwargs.setdefault("experiment", "exp")
        return mp.resolve_checkpoint(spec, repo_root=self.root, cwd=self.root, **kwargs)


class LatestCommittedTests(RepoCase):
    def test_ordered_by_date_not_by_string_and_highest_iteration(self):
        self.put("models/9_30_26_old/model_9999.pt")
        self.put("models/11_2_26_new/model_100.pt")
        want = self.put("models/11_2_26_new/model_900.pt")
        self.put("models/12_1_25_last_year/model_5.pt")
        self.assertEqual(mp.latest_committed_checkpoint(self.root), want)

    def test_skips_dirs_without_a_checkpoint_or_a_date(self):
        want = self.put("models/1_1_26_a/model_1.pt")
        self.put("models/2_1_26_export_only/exported/policy.pt")
        self.put("models/scratch/model_7.pt")
        self.assertEqual(mp.latest_committed_checkpoint(self.root), want)

    def test_untracked_model_is_not_committed(self):
        want = self.put("models/1_1_26_tracked/model_1.pt")
        self.put("models/2_1_26_untracked/model_1.pt")
        git = ["git", "-C", self.root, "-c", "user.email=t@t", "-c", "user.name=t"]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "add", "models/1_1_26_tracked"], check=True)
        self.assertEqual(mp.latest_committed_checkpoint(self.root), want)

    def test_lfs_pointer_is_reported_clearly(self):
        self.put("models/1_1_26_a/model_1.pt", "version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
        with self.assertRaisesRegex(mp.CheckpointError, "Git LFS pointer"):
            mp.latest_committed_checkpoint(self.root)

    def test_no_models_is_an_error(self):
        with self.assertRaisesRegex(mp.CheckpointError, "no committed model"):
            mp.latest_committed_checkpoint(self.root)


class ResolveTests(RepoCase):
    def setUp(self):
        super().setUp()
        self.committed = self.put("models/1_1_26_a/model_10.pt")
        self.old_run = self.put("logs/rsl_rl/exp/run_old/model_50.pt", mtime=1000)
        self.put("logs/rsl_rl/exp/run_new/model_3.pt", mtime=1500)
        self.new_run = self.put("logs/rsl_rl/exp/run_new/model_20.pt", mtime=2000)

    def test_default_is_the_committed_model_even_when_logs_exist(self):
        self.assertEqual(self.resolve(), self.committed)
        self.assertEqual(self.resolve("latest"), self.committed)

    def test_logs_keyword_and_flags_route_to_logs(self):
        self.assertEqual(self.resolve("logs"), self.new_run)
        self.assertEqual(self.resolve(from_logs=True), self.new_run)
        self.assertEqual(self.resolve(load_run="run_old"), self.old_run)
        self.assertEqual(self.resolve("model_3.pt", load_run="run_new"), os.path.join(os.path.dirname(self.new_run), "model_3.pt"))

    def test_load_checkpoint_pattern_selects_within_logs(self):
        got = self.resolve(from_logs=True, load_checkpoint="model_3.pt")
        self.assertEqual(os.path.basename(got), "model_3.pt")

    def test_files_and_directories(self):
        self.assertEqual(self.resolve("logs/rsl_rl/exp/run_old/model_50.pt"), self.old_run)
        self.assertEqual(self.resolve(self.old_run), self.old_run)
        self.assertEqual(self.resolve("models/1_1_26_a"), self.committed)
        self.assertEqual(self.resolve("logs/rsl_rl/exp/run_new"), self.new_run)
        self.assertEqual(self.resolve("logs/rsl_rl/exp"), self.new_run)

    def test_relative_path_falls_back_to_the_repo_root(self):
        got = mp.resolve_checkpoint("models/1_1_26_a", repo_root=self.root, cwd="/", experiment="exp")
        self.assertEqual(got, self.committed)

    def test_url_passes_through(self):
        url = "https://example.com/model_1.pt"
        self.assertEqual(self.resolve(url), url)

    def test_errors_list_what_is_available(self):
        for kwargs in ({"spec": "models/nope/model_1.pt"}, {"spec": "logs", "experiment": "never_trained"},
                       {"load_run": "missing_run"}):
            with self.assertRaises(mp.CheckpointError) as ctx:
                self.resolve(**kwargs)
            self.assertIn("models/1_1_26_a/model_10.pt", str(ctx.exception))


class CliTests(unittest.TestCase):
    def test_missing_checkpoint_exits_nonzero_even_if_systemexit_is_swallowed(self):
        """Isaac's shutdown turns SystemExit into exit code 0, so the failure must not rely on it."""
        script = (
            "import argparse, sys; sys.path.insert(0, sys.argv[1]); import model_paths as mp\n"
            "args = argparse.Namespace(checkpoint='no/such/model_1.pt', load_run=None, experiment_name=None)\n"
            "cfg = argparse.Namespace(experiment_name='e', load_run='.*', load_checkpoint='model_.*.pt')\n"
            "try:\n    mp.resolve_from_cli(args, cfg, [])\nexcept BaseException:\n    sys.exit(0)\n"
        )
        src = os.path.join(os.path.dirname(__file__), "..")
        proc = subprocess.run([sys.executable, "-c", script, src], capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("[ERROR] checkpoint not found: no/such/model_1.pt", proc.stderr)


class DeployProfileSelectionTests(RepoCase):
    """--deploy_profile picks the model the profile points at, unless --checkpoint or a logs flag chooses one."""

    def setUp(self):
        super().setUp()
        self.older = self.put("models/1_1_26_a/model_10.pt")
        self.latest = self.put("models/2_1_26_b/model_20.pt")
        self.run_ckpt = self.put("logs/rsl_rl/e/r/model_5.pt")
        self.profile = self.put("src/deploy/profiles/a.yaml", "policy_path: models/1_1_26_a/exported/policy.pt\n")

    def pick(self, checkpoint=None, deploy_profile="a", load_run=None):
        args = argparse.Namespace(
            checkpoint=checkpoint, load_run=load_run, experiment_name=None, deploy_profile=deploy_profile
        )
        cfg = argparse.Namespace(experiment_name="e", load_run=".*", load_checkpoint="model_.*.pt")
        return mp.resolve_from_cli(args, cfg, [], repo_root=self.root)

    def test_profile_by_name_or_path(self):
        self.assertEqual(mp.deploy_profile_path("a", self.root), self.profile)
        self.assertEqual(mp.deploy_profile_path(self.profile, self.root), self.profile)
        with self.assertRaisesRegex(mp.CheckpointError, "available: a"):
            mp.deploy_profile_path("nope", self.root)

    def test_profile_selects_its_model(self):
        self.assertEqual(mp.checkpoint_for_profile(self.profile, self.root), self.older)
        self.assertEqual(self.pick(), self.older)
        self.assertEqual(self.pick(deploy_profile=None), self.latest)

    def test_explicit_selection_beats_the_profile(self):
        self.assertEqual(self.pick(checkpoint=self.latest), self.latest)
        self.assertEqual(self.pick(load_run="r"), self.run_ckpt)

    def test_profile_without_a_usable_policy_path(self):
        empty = self.put("src/deploy/profiles/empty.yaml", "kp: 1\n")
        with self.assertRaisesRegex(mp.CheckpointError, "policy_path"):
            mp.checkpoint_for_profile(empty, self.root)
        gone = self.put("src/deploy/profiles/gone.yaml", "policy_path: models/3_1_26_c/exported/policy.pt\n")
        with self.assertRaisesRegex(mp.CheckpointError, "3_1_26_c"):
            mp.checkpoint_for_profile(gone, self.root)


class OutputAndProfileTests(RepoCase):
    def test_committed_models_are_never_written_into(self):
        ckpt = self.put("models/1_1_26_a/model_10.pt")
        self.assertEqual(mp.output_dir(ckpt, self.root), os.path.join(self.root, "logs", "play", "1_1_26_a"))

    def test_log_runs_keep_writing_next_to_the_checkpoint(self):
        ckpt = self.put("logs/rsl_rl/exp/run/model_1.pt")
        self.assertEqual(mp.output_dir(ckpt, self.root), os.path.dirname(ckpt))

    def test_deploy_profile_matches_the_model(self):
        ckpt = self.put("models/2_1_26_b/model_1.pt")
        self.put("src/deploy/profiles/a.yaml", "policy_path: models/1_1_26_a/exported/policy.pt\n")
        want = self.put("src/deploy/profiles/b.yaml", "policy_path: models/2_1_26_b/exported/policy.pt  # note\n")
        self.assertEqual(mp.deploy_profile_for(ckpt, self.root), want)
        self.assertIsNone(mp.deploy_profile_for(self.put("logs/rsl_rl/e/r/model_1.pt"), self.root))


if __name__ == "__main__":
    unittest.main()
