# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared fixture for the Isaac-level profile tests (test_profile_isaac.py).

``isaac_app`` starts one headless Kit for the whole pytest process. It must NOT call ``app.close()``: closing the
SimulationApp ends the interpreter from inside the fixture teardown, before pytest has printed its summary, and the
process then exits 0 whatever the tests did (a failing run looked like a pass). Instead the real pytest exit status is
remembered and the process leaves with it in ``pytest_unconfigure``, after the report is out.
"""

import os
import sys

import pytest

_STATE = {"kit_started": False, "status": None}


@pytest.fixture(scope="session")
def isaac_app():
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True)
    _STATE["kit_started"] = True
    yield launcher.app


def pytest_sessionfinish(session, exitstatus):
    _STATE["status"] = int(exitstatus)


def pytest_unconfigure(config):
    if _STATE["kit_started"] and _STATE["status"] is not None:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(_STATE["status"])  # Kit's own shutdown can hang or swallow the status
