# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
@brief Start the live-graph dashboard (src/common/live_dashboard.py + a feh viewer) from inside a deploy run.

@details
This replaces the separate tmux dashboard / viewer panes: with `--live_dashboard` (or `live_dashboard: true` in a
deploy profile) deploy_real.py spawns both itself, pointed at the run's own --live_plot log folder, and tears them
down at exit. Same subprocess + atexit pattern as launch_slider() and preflight_check.launch_live_dashboard().

Deliberately free of torch / SDK imports so it is unit-testable anywhere (see tests/test_dashboard_launch.py):
the process launcher, `which`, sleeping and atexit registration are all injectable.
"""

from __future__ import annotations

import atexit
import os
import shutil
import subprocess
import sys
import threading
import time

DEFAULT_OUTPUT = "/tmp/hardware_dashboard.png"  # not training's /tmp/dashboard.png, so the two never collide
# Training-only panels: deploy never logs them, so they would just render blank.
EXCLUDE_PANELS = "Mean reward,Mean episode length,Velocity tracking error"


def _dashboard_script() -> str:
    """
    @brief Path of src/common/live_dashboard.py.

    @return Absolute path.
    """
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common", "live_dashboard.py")


def dashboard_argv(python: str, script: str, logdir: str, output_png: str, interval: float = 0.5) -> list[str]:
    """
    @brief Command line for the PNG-writing dashboard. --max-points 500 / --y-range-multiplier 2.0 are the same as the
    hardware tmux pane used: deploy logs per control tick, so the default 100-point window is only ~2 s.

    @param python Interpreter that runs the dashboard.
    @param script Path of live_dashboard.py.
    @param logdir TensorBoard folder the dashboard reads.
    @param output_png PNG the dashboard writes.
    @param interval Seconds between redraws.
    @return argv list.
    """
    return [
        python, script,
        "--logdir", logdir,
        "--output", output_png,
        "--interval", str(interval),
        "--max-points", "500",
        "--exclude-panels", EXCLUDE_PANELS,
        "--y-range-multiplier", "2.0",
    ]


def viewer_argv(output_png: str, interval: float = 0.5) -> list[str]:
    """
    @brief Command line for feh showing the dashboard PNG and reloading it.

    @param output_png PNG to show.
    @param interval Seconds between reloads.
    @return argv list.
    """
    return ["feh", "--scale-down", "--reload", str(interval), output_png]


def _open_viewer_when_ready(
    dashboard_proc, output_png: str, interval: float, startup_timeout: float, *, popen, register, sleep
) -> None:
    """
    @brief Wait for the dashboard's first frame, then open feh. `feh --reload` does NOT wait for a missing file (it
    exits immediately), so launching it back-to-back with the generator never works -- poll for the PNG first.

    @param dashboard_proc The dashboard process; the wait stops if it exits.
    @param output_png PNG to wait for and show.
    @param interval feh reload interval in seconds.
    @param startup_timeout Seconds to wait for the first frame.
    @param popen Process launcher. Injected for tests; the default is the real one.
    @param register Exit-hook registrar used to terminate feh. Injected for tests; the default is the real one.
    @param sleep Sleep function. Injected for tests; the default is the real one.
    """
    waited, step = 0.0, 0.2
    while not os.path.exists(output_png):
        if dashboard_proc.poll() is not None:
            print(f"[WARN] live_dashboard.py exited early (code {dashboard_proc.returncode}) before producing "
                  f"{output_png}; not opening the viewer. Check its output above.")
            return
        if waited >= startup_timeout:
            print(f"[WARN] No dashboard frame at {output_png} after {startup_timeout:.0f}s; not opening the viewer "
                  "(the generator is still running -- open the PNG yourself).")
            return
        sleep(step)
        waited += step
    register(popen(viewer_argv(output_png, interval)).terminate)
    print(f"[INFO] Live dashboard viewer opened on {output_png}.")


def start(
    logdir: str,
    output_png: str = DEFAULT_OUTPUT,
    viewer: bool = True,
    interval: float = 0.5,
    startup_timeout: float = 60.0,
    *,
    python: str | None = None,
    popen=subprocess.Popen,
    which=shutil.which,
    environ=None,
    register=atexit.register,
    sleep=time.sleep,
    spawn_thread: bool = True,
):
    """
    @brief Spawn the dashboard (and, if `viewer`, feh once the first frame exists). Returns the dashboard process.

    @details The viewer wait runs on a daemon thread by default so a slow matplotlib import never delays the deploy
    startup / pre-release checklist. Never raises for a missing display or feh: the run matters more than the graphs.

    @param logdir TensorBoard folder the dashboard reads.
    @param output_png PNG the dashboard writes; a stale one is removed first.
    @param viewer Open feh on the PNG.
    @param interval Seconds between redraws and reloads.
    @param startup_timeout Seconds to wait for the first frame before giving up on the viewer.
    @param python Interpreter for the dashboard; None uses sys.executable.
    @param popen Process launcher. Injected for tests; the default is the real one.
    @param which Executable lookup used to find feh. Injected for tests; the default is the real one.
    @param environ Environment checked for DISPLAY; None uses os.environ.
    @param register Exit-hook registrar used to terminate the processes. Injected for tests; the default is the real
    one.
    @param sleep Sleep function. Injected for tests; the default is the real one.
    @param spawn_thread Wait for the first frame on a daemon thread (False waits inline, for tests).
    @return The dashboard process.
    """
    environ = os.environ if environ is None else environ
    try:  # a PNG left by an earlier run would be shown immediately as a stale frame
        os.remove(output_png)
    except FileNotFoundError:
        pass
    proc = popen(dashboard_argv(python or sys.executable, _dashboard_script(), logdir, output_png, interval))
    register(proc.terminate)
    print(f"[INFO] Live dashboard generator started: {logdir} -> {output_png}")
    if not viewer:
        return proc
    if not environ.get("DISPLAY"):
        print(f"[WARN] No DISPLAY: not opening the viewer. Open {output_png} yourself.")
        return proc
    if which("feh") is None:
        print(f"[WARN] feh is not installed: not opening the viewer. Open {output_png} yourself.")
        return proc
    args = (proc, output_png, interval, startup_timeout)
    kw = {"popen": popen, "register": register, "sleep": sleep}
    if spawn_thread:
        threading.Thread(target=_open_viewer_when_ready, args=args, kwargs=kw, daemon=True).start()
    else:
        _open_viewer_when_ready(*args, **kw)
    return proc
