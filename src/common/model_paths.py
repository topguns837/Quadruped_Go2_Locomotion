# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Which checkpoint play / eval load, and where they write.

The default is the latest committed model under ``models/``; ``logs/`` runs are used only when asked for. Stdlib only:
``docker/isaaclab-shell.sh`` runs this on the host to pre-type the checkpoint path.

    python3 src/common/model_paths.py latest     # prints models/<name>/model_<N>.pt
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DATED_DIR = re.compile(r"(\d{1,2})_(\d{1,2})_(\d{2})_.+")  # M_D_YY_<name>, see models/README.md
_CHECKPOINT = re.compile(r"model_(\d+)\.pt")
_LFS_HEADER = b"version https://git-lfs"


class CheckpointError(RuntimeError):
    """No checkpoint matches the request. The message says what is available."""


def _checkpoints(directory: str) -> list[tuple[int, str]]:
    if not os.path.isdir(directory):
        return []
    found = ((_CHECKPOINT.fullmatch(name), name) for name in os.listdir(directory))
    return sorted((int(m.group(1)), os.path.join(directory, name)) for m, name in found if m)


def _tracked_files(repo_root: str) -> set[str] | None:
    """Git-tracked files under models/, or None when git cannot tell (no repo, no git)."""
    try:
        out = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", repo_root, "ls-files", "-z", "models"],
            capture_output=True, check=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return {os.path.join(repo_root, p) for p in out.decode().split("\0") if p} or None


def _committed(repo_root: str) -> list[str]:
    """The highest checkpoint of every committed model, oldest model first."""
    models = os.path.join(repo_root, "models")
    tracked = _tracked_files(repo_root)
    result = []
    for name in os.listdir(models) if os.path.isdir(models) else []:
        date = _DATED_DIR.fullmatch(name)
        if not date:
            continue
        ckpts = [p for _, p in _checkpoints(os.path.join(models, name)) if tracked is None or p in tracked]
        if ckpts:
            month, day, year = (int(g) for g in date.groups())
            result.append(((year, month, day, name), ckpts[-1]))
    return [path for _, path in sorted(result)]


def _require_real_file(path: str) -> str:
    with open(path, "rb") as f:
        if f.read(len(_LFS_HEADER)) == _LFS_HEADER:
            raise CheckpointError(f"{path} is a Git LFS pointer, not model weights. Run `git lfs pull` on the host.")
    return path


def latest_committed_checkpoint(repo_root: str = REPO_ROOT) -> str:
    committed = _committed(repo_root)
    if not committed:
        raise CheckpointError(f"no committed model with a model_<N>.pt under {os.path.join(repo_root, 'models')}")
    return _require_real_file(committed[-1])


def _available(repo_root: str, experiment_dir: str) -> str:
    committed = [os.path.relpath(p, repo_root) for p in _committed(repo_root)]
    logs_root = os.path.dirname(experiment_dir)
    runs = []
    for exp in sorted(os.listdir(logs_root)) if os.path.isdir(logs_root) else []:
        for run in sorted(os.listdir(os.path.join(logs_root, exp))):
            ckpts = _checkpoints(os.path.join(logs_root, exp, run))
            if ckpts:
                runs.append(os.path.relpath(ckpts[-1][1], repo_root))
    return "\n".join(
        ["Committed models:", *[f"  {p}" for p in committed or ["(none)"]],
         "Local runs under logs/rsl_rl:", *[f"  {p}" for p in runs or ["(none)"]]]
    )


def _newest_in_experiment(experiment_dir: str, load_run: str | None, load_checkpoint: str | None) -> str | None:
    """Newest checkpoint (by file time) over the runs matching ``load_run``; the highest iteration within a run."""
    best: list[tuple[float, str]] = []
    for run in os.listdir(experiment_dir) if os.path.isdir(experiment_dir) else []:
        if load_run and not re.match(load_run, run):
            continue
        ckpts = _checkpoints(os.path.join(experiment_dir, run))
        if load_checkpoint:
            ckpts = [c for c in ckpts if re.match(load_checkpoint, os.path.basename(c[1]))]
        if ckpts:
            best.append((os.path.getmtime(ckpts[-1][1]), ckpts[-1][1]))
    return max(best)[1] if best else None


def resolve_checkpoint(
    spec: str | None = None,
    *,
    experiment: str,
    from_logs: bool = False,
    load_run: str | None = None,
    load_checkpoint: str | None = None,
    repo_root: str = REPO_ROOT,
    cwd: str | None = None,
) -> str:
    """The checkpoint to load.

    Args:
        spec: The ``--checkpoint`` value: nothing or ``latest`` (latest committed model), ``logs``, a file, a
            directory (model, run or experiment), a bare ``model_<N>.pt`` together with a logs request, or a URL.
        experiment: Experiment name under ``logs/rsl_rl/`` used for logs requests.
        from_logs: The caller asked for a local run (``--experiment_name`` or an ``agent.experiment_name`` override).
        load_run: ``--load_run`` pattern; implies a logs request.
        load_checkpoint: File-name pattern for logs requests.

    Raises:
        CheckpointError: Nothing matches.
    """
    if spec and "://" in spec:
        return spec
    from_logs = from_logs or load_run is not None or spec == "logs"
    experiment_dir = os.path.join(repo_root, "logs", "rsl_rl", experiment)
    bare_name = bool(spec) and from_logs and os.path.basename(spec) == spec and _CHECKPOINT.fullmatch(spec)

    if spec and spec not in ("latest", "logs") and not bare_name:
        for base in (cwd or os.getcwd(), repo_root):
            path = os.path.abspath(os.path.join(base, os.path.expanduser(spec)))
            if os.path.isfile(path):
                return _require_real_file(path)
            if os.path.isdir(path):
                ckpts = _checkpoints(path)
                found = ckpts[-1][1] if ckpts else _newest_in_experiment(path, None, None)
                if found:
                    return _require_real_file(found)
                raise CheckpointError(f"no model_<N>.pt in {path}\n{_available(repo_root, experiment_dir)}")
        raise CheckpointError(f"checkpoint not found: {spec}\n{_available(repo_root, experiment_dir)}")

    if spec == "latest" or not from_logs:
        return latest_committed_checkpoint(repo_root)

    pattern = re.escape(spec) + "$" if bare_name else load_checkpoint
    found = _newest_in_experiment(experiment_dir, load_run, pattern)
    if not found:
        wanted = f"run '{load_run}'" if load_run else "any run"
        raise CheckpointError(
            f"no checkpoint for {wanted} in {experiment_dir}\n{_available(repo_root, experiment_dir)}"
        )
    return _require_real_file(found)


def deploy_profile_path(spec: str, repo_root: str = REPO_ROOT) -> str:
    """A ``--deploy_profile`` value: a name under ``src/deploy/profiles/`` (as in deploy_real.py) or a YAML path."""
    profiles = os.path.join(repo_root, "src", "deploy", "profiles")
    path = spec if spec.endswith((".yaml", ".yml")) else os.path.join(profiles, f"{spec}.yaml")
    if os.path.isfile(path):
        return os.path.abspath(path)
    names = sorted(f[:-5] for f in os.listdir(profiles) if f.endswith(".yaml")) if os.path.isdir(profiles) else []
    raise CheckpointError(f"deploy profile '{spec}' not found; available: {', '.join(names) or '(none)'}")


def checkpoint_for_profile(profile: str, repo_root: str = REPO_ROOT) -> str:
    """The checkpoint behind a deploy profile: the highest one beside its ``policy_path``'s ``exported/`` folder."""
    with open(profile) as f:
        found = re.search(r"^policy_path:\s*['\"]?([^'\"#\s]+)", f.read(), re.MULTILINE)
    if not found:
        raise CheckpointError(f"{profile} has no policy_path")
    directory = os.path.dirname(os.path.join(repo_root, found.group(1)))
    if os.path.basename(directory) == "exported":
        directory = os.path.dirname(directory)
    if not _checkpoints(directory):
        raise CheckpointError(f"{profile}: no model_<N>.pt in {directory} (policy_path: {found.group(1)})")
    return _require_real_file(_checkpoints(directory)[-1][1])


def resolve_from_cli(args, agent_cfg, hydra_args: list[str], repo_root: str = REPO_ROOT) -> str:
    """``resolve_checkpoint`` for a script using cli_args' flags. Prints nothing; exits with a readable message.

    A local run is used only when asked for: ``--checkpoint logs``, ``--load_run``, ``--experiment_name`` (or the
    matching ``agent.*`` Hydra overrides). Without any of those or ``--checkpoint``, a ``--deploy_profile`` picks the
    model it points at.
    """
    load_run = args.load_run
    if load_run is None and getattr(agent_cfg, "load_run", ".*") != ".*":
        load_run = agent_cfg.load_run
    asked_logs = args.experiment_name is not None or any(a.startswith("agent.experiment_name=") for a in hydra_args)
    try:
        profile = getattr(args, "deploy_profile", None)
        if profile:
            profile = deploy_profile_path(profile, repo_root)  # a mistyped name fails even if --checkpoint wins
            if args.checkpoint is None and load_run is None and not asked_logs:
                return checkpoint_for_profile(profile, repo_root)
        return resolve_checkpoint(
            args.checkpoint,
            experiment=args.experiment_name or agent_cfg.experiment_name,
            from_logs=asked_logs,
            load_run=load_run,
            # cli_args copies --checkpoint into load_checkpoint, so it is a file pattern only without --checkpoint
            load_checkpoint=None if args.checkpoint else agent_cfg.load_checkpoint,
            repo_root=repo_root,
        )
    except CheckpointError as e:
        # Kit's shutdown swallows SystemExit and exits 0, so leave directly: scripts must see the failure. Nothing
        # (env, files) has been created yet at this point.
        print(f"[ERROR] {e}", file=sys.stderr, flush=True)
        sys.stdout.flush()
        os._exit(1)


def _committed_model_name(checkpoint: str, repo_root: str) -> str | None:
    rel = os.path.relpath(os.path.realpath(checkpoint), os.path.realpath(os.path.join(repo_root, "models")))
    parts = rel.split(os.sep)
    return None if parts[0] == os.pardir or len(parts) < 2 else parts[0]


def output_dir(checkpoint: str, repo_root: str = REPO_ROOT) -> str:
    """Where play / eval write (export, videos, diagnostics). Never inside ``models/``: those files are committed
    and ``exported/policy.pt`` is what the robot deploys. Other checkpoints keep writing next to themselves."""
    checkpoint = os.path.join(repo_root, checkpoint)
    name = _committed_model_name(checkpoint, repo_root)
    return os.path.join(repo_root, "logs", "play", name) if name else os.path.dirname(checkpoint)


def deploy_profile_for(checkpoint: str, repo_root: str = REPO_ROOT) -> str | None:
    """The deploy profile whose ``policy_path`` belongs to the same committed model, or None."""
    name = _committed_model_name(os.path.join(repo_root, checkpoint), repo_root)
    profiles = os.path.join(repo_root, "src", "deploy", "profiles")
    if not name or not os.path.isdir(profiles):
        return None
    for file in sorted(os.listdir(profiles)):
        if file.endswith(".yaml"):
            with open(os.path.join(profiles, file)) as f:
                if re.search(rf"^policy_path:\s*['\"]?models/{re.escape(name)}/", f.read(), re.MULTILINE):
                    return os.path.join(profiles, file)
    return None


def main(argv: list[str]) -> int:
    if argv != ["latest"]:
        print("usage: model_paths.py latest", file=sys.stderr)
        return 2
    try:
        print(os.path.relpath(latest_committed_checkpoint(), REPO_ROOT))
    except CheckpointError as e:
        print(f"model_paths: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
