# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The tmux ``play`` and Isaac-vs-MuJoCo ``eval`` commands must default to the latest committed model.

Regression test for ``FileNotFoundError: logs/rsl_rl/go2_obs_stacking_with_height``: the pre-typed commands named no
checkpoint, so they searched only ``logs/`` and crashed on any machine that had never trained.

Runs the real ``docker/isaaclab-shell.sh`` with fake ``docker``, ``tmux``, ``xhost`` and ``nvidia-smi`` first on PATH,
and reads back the commands it types into each tmux pane. Nothing real is started. No Isaac, GPU or Docker needed:

    python3 -m unittest discover -s src/common/tests -p 'test_default_checkpoint.py'
"""

import ast
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest

import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SHELL_SCRIPT = os.path.join(REPO, "docker", "isaaclab-shell.sh")
EVAL_SCRIPT = os.path.join(REPO, "src", "play", "eval_velocity_tracking.py")
GPU_VRAM_MIB = {"weak": 6144, "strong": 24576}

FAKES = {
    # `compose down/up` and `exec ... test -f` succeed; the final `exec -it NAME bash -lc <tmux script>` runs the
    # script with the fake tmux. `bash -c` (not -lc) so a login shell cannot reset PATH back to the real tools.
    "docker": '#!/usr/bin/env bash\nif [ "$1" = exec ] && [ "$2" = -it ]; then exec bash -c "${@: -1}"; fi\nexit 0\n',
    "tmux": (
        "#!/usr/bin/env bash\n"
        'if [ "$1" = send-keys ]; then printf \'%s\\0%s\\0\' "$3" "$4" >> "$TMUX_LOG"; fi\n'
        'case " $* " in *" -P "*) echo "%$RANDOM";; esac\nexit 0\n'
    ),
    "xhost": "#!/usr/bin/env bash\nexit 0\n",
    "nvidia-smi": '#!/usr/bin/env bash\necho "$FAKE_VRAM_MIB"\n',
}


def typed_commands(gpu: str) -> list[str]:
    """Every command the shell script types into a tmux pane on a machine of this GPU class."""
    with tempfile.TemporaryDirectory() as tmp:
        for name, body in FAKES.items():
            path = os.path.join(tmp, name)
            with open(path, "w") as f:
                f.write(body)
            os.chmod(path, 0o755)
        log = os.path.join(tmp, "tmux.log")
        env = dict(os.environ, PATH=f"{tmp}:{os.environ['PATH']}", TMUX_LOG=log, FAKE_VRAM_MIB=str(GPU_VRAM_MIB[gpu]))
        env.pop("DISPLAY", None)
        proc = subprocess.run(["bash", SHELL_SCRIPT], env=env, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise AssertionError(f"isaaclab-shell.sh failed ({proc.returncode}): {proc.stderr}")
        with open(log) as f:
            parts = f.read().split("\0")
    return parts[1::2]  # records are (target pane, command)


def command_for(commands: list[str], script: str) -> list[str]:
    found = [c for c in commands if re.search(rf"(^|\s)\S*{re.escape(script)}(\s|$)", c)]
    if len(found) != 1:
        raise AssertionError(f"expected exactly one {script} command, got {found}")
    return shlex.split(found[0])


def flag_value(argv: list[str], flag: str) -> str | None:
    for i, arg in enumerate(argv):
        if arg == flag and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(flag + "="):
            return arg.split("=", 1)[1]
    return None


def latest_committed_model() -> str:
    """Independent of the code under test: newest ``models/M_D_YY_*`` tracked by git, highest ``model_N.pt``."""
    tracked = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", REPO, "ls-files", "models"], capture_output=True, text=True, check=True
    ).stdout.split()
    candidates = []
    for path in tracked:
        m = re.fullmatch(r"models/(\d+)_(\d+)_(\d+)_[^/]*/model_(\d+)\.pt", path)
        if m:
            month, day, year, iteration = (int(g) for g in m.groups())
            candidates.append(((year, month, day, iteration), path))
    return max(candidates)[1]


def eval_default_mujoco_config() -> str | None:
    """The ``--mujoco_config`` default declared by eval_velocity_tracking.py (read without importing Isaac)."""
    with open(EVAL_SCRIPT) as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args and getattr(node.args[0], "value", None) == "--mujoco_config":
            return next(ast.literal_eval(k.value) for k in node.keywords if k.arg == "default")
    raise AssertionError("--mujoco_config argument not found in eval_velocity_tracking.py")


class DefaultCheckpointTests(unittest.TestCase):
    def _assert_defaults_to_latest(self, gpu: str, script: str):
        argv = command_for(typed_commands(gpu), script)
        checkpoint = flag_value(argv, "--checkpoint")
        expected = latest_committed_model()
        self.assertIsNotNone(
            checkpoint,
            f"[{gpu} GPU] the typed {script} command names no --checkpoint, so it searches only logs/ and crashes on "
            f"a machine that never trained:\n  {' '.join(argv)}",
        )
        self.assertEqual(checkpoint, expected, f"[{gpu} GPU] {script} should default to the latest committed model")
        self.assertTrue(os.path.isfile(os.path.join(REPO, checkpoint)), f"{checkpoint} does not exist")

    def test_weak_gpu_play_defaults_to_latest_committed_model(self):
        self._assert_defaults_to_latest("weak", "play.py")

    def test_strong_gpu_play_defaults_to_latest_committed_model(self):
        self._assert_defaults_to_latest("strong", "play.py")

    def test_weak_gpu_eval_defaults_to_latest_committed_model(self):
        self._assert_defaults_to_latest("weak", "eval_velocity_tracking.py")

    def test_strong_gpu_eval_defaults_to_latest_committed_model(self):
        self._assert_defaults_to_latest("strong", "eval_velocity_tracking.py")

    def test_eval_mujoco_config_belongs_to_the_default_model(self):
        """The MuJoCo half needs the deploy profile (history length, gains) of the model Isaac loads."""
        for gpu in GPU_VRAM_MIB:
            argv = command_for(typed_commands(gpu), "eval_velocity_tracking.py")
            config = flag_value(argv, "--mujoco_config") or eval_default_mujoco_config()
            model_dir = os.path.dirname(latest_committed_model())
            if config is None:  # automatic: resolved from the checkpoint at run time
                sys.path.insert(0, os.path.join(REPO, "src", "common"))
                import model_paths

                config = model_paths.deploy_profile_for(latest_committed_model())
            with open(os.path.join(REPO, str(config))) as f:
                policy_path = yaml.safe_load(f)["policy_path"]
            self.assertTrue(
                policy_path.startswith(model_dir + "/"),
                f"[{gpu} GPU] eval uses {config} (policy {policy_path}), not the profile of {model_dir}",
            )


if __name__ == "__main__":
    unittest.main()
