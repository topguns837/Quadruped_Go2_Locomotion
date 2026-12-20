# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
@brief Optional ``relay:`` block of a deploy profile (src/deploy/configs/safety_profiles.yaml) for
deploy_real_wireless.py.

@details Pure YAML + validation, no torch / SDK, so it is unit-testable anywhere. The block's keys map onto the wireless
script's relay flags; the result is fed to argparse ``set_defaults`` so precedence stays CLI > profile > default.
deploy_real.py (wired) ignores the block.
"""

from __future__ import annotations

import ipaddress

import yaml

# block key -> argparse dest in deploy_real_wireless.py's relay parser
BLOCK_TO_DEST = {
    "host": "relay_host",
    "key_file": "relay_key_file",
    "control_port": "relay_control_port",
    "cmd_port": "relay_cmd_port",
    "cmd_rate_hz": "relay_cmd_rate_hz",
    "log_nic": "log_nic",
}
RELAY_DESTS = tuple(BLOCK_TO_DEST.values())

# The robot's wired motor LAN. A relay host (or a modem subnet) here collides with the Jetson's eth0.
ROBOT_LAN = ipaddress.ip_network("192.168.123.0/24")


def _need_str(profile: str, key: str, v) -> str:
    """
    @brief Validate a non-empty string value.

    @param profile Safety profile name, for error messages.
    @param key Key within the relay block, for error messages.
    @param v Value from the YAML.
    @return v.
    @throws ValueError v is not a non-empty string.
    """
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"profile '{profile}' relay.{key} must be a non-empty string, got {v!r}")
    return v


def _need_port(profile: str, key: str, v) -> int:
    """
    @brief Validate a TCP/UDP port number.

    @param profile Safety profile name, for error messages.
    @param key Key within the relay block, for error messages.
    @param v Value from the YAML.
    @return v.
    @throws ValueError v is not an integer in 1..65535.
    """
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 65535:
        raise ValueError(f"profile '{profile}' relay.{key} must be a port 1-65535, got {v!r}")
    return v


def _need_rate(profile: str, key: str, v) -> float:
    """
    @brief Validate a positive rate.

    @param profile Safety profile name, for error messages.
    @param key Key within the relay block, for error messages.
    @param v Value from the YAML.
    @return v as a float.
    @throws ValueError v is not a positive number.
    """
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
        raise ValueError(f"profile '{profile}' relay.{key} must be a positive number, got {v!r}")
    return float(v)


def _host(profile: str, key: str, v) -> str:
    """
    @brief Validate the relay host: a hostname, or an IP address that is not on the robot's motor LAN.

    @param profile Safety profile name, for error messages.
    @param key Key within the relay block, for error messages.
    @param v Value from the YAML.
    @return v.
    @throws ValueError v is empty or an address in 192.168.123.0/24.
    """
    v = _need_str(profile, key, v)
    try:
        ip = ipaddress.ip_address(v)
    except ValueError:
        return v  # a hostname: nothing to check
    if ip in ROBOT_LAN:
        raise ValueError(
            f"profile '{profile}' relay.host {v} is on the robot's motor LAN {ROBOT_LAN}; the relay host must be "
            "the Jetson's address on the modem/WiFi subnet (never 192.168.123.x)")
    return v


_CHECK = {"host": _host, "key_file": _need_str, "control_port": _need_port, "cmd_port": _need_port,
          "cmd_rate_hz": _need_rate, "log_nic": _need_str}


def load_relay_block(path: str, name: str) -> dict:
    """
    @brief Return ``{relay_flag_dest: value}`` from profile ``name``'s ``relay:`` block ({} when it has none).

    @details
    Validation is strict so a typo fails at startup rather than silently running against the wrong host.

    @param path Safety-profiles YAML.
    @param name Profile name.
    @return {relay_flag_dest: validated value}; empty when the profile has no relay block.
    @throws ValueError Unknown profile, a non-mapping block, an unknown key or a bad value.
    """
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    if name not in data:
        raise ValueError(f"profile '{name}' not found in {path}. Available: {sorted(data)}")
    profile = data[name]
    if not isinstance(profile, dict) or "relay" not in profile:
        return {}
    block = profile["relay"]
    if not isinstance(block, dict):
        raise ValueError(f"profile '{name}' relay: must be a mapping, got {type(block).__name__}")
    bad = [k for k in block if k not in BLOCK_TO_DEST]
    if bad:
        raise ValueError(f"profile '{name}' relay: has unknown key(s) {bad}; allowed: {sorted(BLOCK_TO_DEST)}")
    return {BLOCK_TO_DEST[k]: _CHECK[k](name, k, v) for k, v in block.items()}
