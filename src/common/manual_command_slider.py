# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
@brief Slider window for src/play/play.py's --manual_commands mode.

@details Runs under the container's plain system Python (`python3`), never `isaaclab -p` -- Isaac Sim's bundled
Python has no tkinter/Qt/GTK bindings at all (see docker/Dockerfile's note next to the python3-tk apt
install). This script and play.py are two separate processes that never import each other; they only agree
on a shared JSON file (--command_file) that this script writes to and play.py polls.

Usage (normally auto-launched by play.py's --manual_commands mode, but also runnable standalone, e.g. to
reopen the window after closing it by accident, as long as play.py is still polling the same file).
Use the absolute path, not bare "python3" -- this container's ~/.bashrc aliases the bare name to Isaac
Sim's bundled Python (no tkinter) for interactive shells:
    /usr/bin/python3 src/common/manual_command_slider.py --command_file /tmp/manual_command.json
"""

import argparse
import json
import os
import tkinter as tk

# (label, key, min, max, initial, units) -- one slider per command component, in the exact order
# play.py's poll loop expects: [lin_vel_x, lin_vel_y, ang_vel_z, pitch, lean, height]. Ranges match
# CommandsCfg.ranges in env_cfg.py (src/common/tests/test_manual_command_slider.py checks them
# against that file).
#
# Height is the COMMANDED stance height (m). Policies with a 5-wide command ignore it; height-command policies take
# it as their sixth command component. 0.337 m is the default stance (CommandsCfg.nominal_height); the range
# 0.28-0.38 is what the policy is trained over (see mdp/height_command.py).
NOMINAL_HEIGHT = 0.337
SLIDERS = [
    ("lin_vel_x", "lin_vel_x (m/s)", -1.0, 1.0, 0.0),
    ("lin_vel_y", "lin_vel_y (m/s)", -1.0, 1.0, 0.0),
    ("ang_vel_z", "ang_vel_z (rad/s)", -1.0, 1.0, 0.0),
    ("pitch", "pitch (rad)", -0.6, 0.6, 0.0),
    ("lean", "lean (rad)", -0.3, 0.3, 0.0),
    ("height", "height (m)", 0.28, 0.38, NOMINAL_HEIGHT),
]


def neutral_values() -> dict:
    """
    @brief Every slider at its starting value: zero motion/pitch/lean at the nominal stance height. NOT all zeros -- 0 m
    is outside the height slider's range, and Tk would clamp the slider while the file still said 0.

    @return {key: starting value} for every slider.
    """
    return {key: initial for key, _label, _lo, _hi, initial in SLIDERS}


def build_command_dict(lin_vel_x, lin_vel_y, ang_vel_z, pitch, lean, height=NOMINAL_HEIGHT) -> dict:
    """
    @brief Pack the six slider values into the command dict that play.py reads.

    @details Pure function (no Tkinter/file I/O) so it's directly unit-testable.

    @param lin_vel_x Forward velocity command (m/s).
    @param lin_vel_y Sideways velocity command (m/s).
    @param ang_vel_z Yaw rate command (rad/s).
    @param pitch Body pitch command (rad).
    @param lean Body lean (roll) command (rad).
    @param height Commanded stance height (m); ignored by 5-command policies.
    @return {component name: value}, in play.py's command order.
    """
    return {
        "lin_vel_x": lin_vel_x,
        "lin_vel_y": lin_vel_y,
        "ang_vel_z": ang_vel_z,
        "pitch": pitch,
        "lean": lean,
        "height": height,
    }


def write_command_file(path: str, command: dict) -> None:
    """
    @brief Atomically write `command` as JSON to `path` (temp file + os.replace), so a concurrent reader (play.py's poll
    loop) never sees a partially-written file.

    @param path JSON file play.py polls.
    @param command Command dict from build_command_dict.
    """
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(command, f)
    os.replace(tmp_path, path)


def main():
    """
    @brief Open the slider window and write the command file whenever a slider moves.
    """
    parser = argparse.ArgumentParser(description="Slider window for play.py's --manual_commands mode.")
    parser.add_argument("--command_file", type=str, default="/tmp/manual_command.json")
    args = parser.parse_args()

    root = tk.Tk()
    root.title("Manual command")

    values = neutral_values()
    scales: dict[str, tk.Scale] = {}

    def on_change(key, value):
        """
        @brief Store one slider's new value and rewrite the command file.

        @param key Command component the slider controls.
        @param value New slider value (Tk passes a string).
        """
        values[key] = float(value)
        write_command_file(args.command_file, build_command_dict(**values))

    for key, label, lo, hi, initial in SLIDERS:
        tk.Label(root, text=label).pack(anchor="w", padx=8)
        scale = tk.Scale(
            root,
            from_=lo,
            to=hi,
            resolution=0.005 if key == "height" else 0.01,
            orient=tk.HORIZONTAL,
            length=300,
            command=lambda v, key=key: on_change(key, v),
        )
        scale.set(initial)
        scale.pack(padx=8, pady=(0, 8))
        scales[key] = scale

    def zero_all():
        """
        @brief Snaps every slider back to neutral (zero motion, nominal stance height) and writes it immediately -- a
        single click to get back to a standing-still command without dragging each slider back by hand.
        """
        for key, neutral in neutral_values().items():
            values[key] = neutral
            scales[key].set(neutral)
        write_command_file(args.command_file, build_command_dict(**values))

    tk.Button(
        root, text="ZERO ALL", command=zero_all, bg="red", fg="white",
        activebackground="#aa0000", activeforeground="white", font=("TkDefaultFont", 10, "bold"),
    ).pack(padx=8, pady=(4, 12), fill="x")

    # Write the initial (all-default) command immediately, so play.py's poller has a valid file to read
    # even before any slider is touched.
    write_command_file(args.command_file, build_command_dict(**values))

    root.mainloop()


if __name__ == "__main__":
    main()
