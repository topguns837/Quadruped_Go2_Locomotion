# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Live camera window: RGB and depth of one robot, with a dropdown to pick which robot.

Runs under the system Python (``/usr/bin/python3``), never ``isaaclab -p``: Isaac Sim's bundled Python has no tkinter.
It needs only tkinter (the container's system Python has no numpy). It reads the folder the simulator writes (see src/common/camera_feed.py) and writes
the chosen robot back to it, so you can open it, close it and reopen it while the simulator keeps running:

    /usr/bin/python3 src/common/camera_viewer.py --camera_feed_dir /tmp/camera_feed

play.py and train.py start it for you when given --camera_feed.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_feed as cf  # noqa: E402

STALE_AFTER_S = 2.0
POLL_MS = 8  # well under the sim's 20 ms control step, so no frame waits for the next poll
FPS_WINDOW_S = 1.0
TARGET_WIDTH_PX = 424


def to_ppm(rgb: bytes, width: int, height: int, scale: int = 1) -> bytes:
    """RGB bytes (3 per pixel, row by row) as binary PPM, every pixel repeated ``scale`` times in both directions.

    Tk's PhotoImage reads PPM directly, which is why the window needs neither Pillow nor numpy.
    """
    if len(rgb) != 3 * width * height:
        raise ValueError(f"expected {3 * width * height} bytes for {width}x{height}, got {len(rgb)}")
    if scale > 1:
        rows = []
        for y in range(height):
            row = b"".join(rgb[3 * (y * width + x) : 3 * (y * width + x) + 3] * scale for x in range(width))
            rows.append(row * scale)
        rgb = b"".join(rows)
        width, height = width * scale, height * scale
    return b"P6\n%d %d\n255\n" % (width, height) + rgb


def env_labels(num_envs: int) -> list[str]:
    return [f"env {i}" for i in range(num_envs)]


def env_from_label(label: str) -> int:
    prefix, _, number = label.partition(" ")
    if prefix != "env" or not number.isdigit():
        raise ValueError(f"not an env label: {label!r}")
    return int(number)


def is_new_frame(frame: dict | None, drawn: tuple[int, int] | None) -> bool:
    """True when ``frame`` is not the (env, step) already on screen, so unchanged frames are not redrawn."""
    return frame is not None and (frame["env"], frame["step"]) != drawn


def frame_rate(arrivals: list[float], now: float) -> float:
    """New frames per second over the last second, from the wall-clock times they were first seen."""
    return float(sum(1 for t in arrivals if now - FPS_WINDOW_S <= t <= now)) / FPS_WINDOW_S


def status_text(meta: dict | None, frame: dict | None, now: float, fps: float | None = None) -> str:
    if meta is None or frame is None:
        return "Waiting for the simulator to publish a frame..."
    age = now - frame["written_at"]
    text = f"env {frame['env']}   step {frame['step']}   {meta.get('backend', '?')} backend"
    if fps is not None:
        text += f"   {fps:.0f} fps"
    if age > STALE_AFTER_S:
        text += f"   STALE: last frame {age:.0f} s ago (is the simulator running?)"
    return text


def depth_legend(meta: dict | None) -> str:
    """What the depth colours mean: the range is fixed, so a colour is the same distance in every window (RealSense Viewer's
    own scale is 0-4 m, autoscaled, so its colours are not comparable)."""
    if meta is None:
        return ""
    return f"Jet colours, blue {meta['near']} m to dark red {meta['far']} m; black = no reading or out of that range"


def rgb_placeholder(meta: dict | None) -> str:
    if meta is not None and meta.get("backend") == "real":
        return "No RGB in a replayed clip."
    if meta is not None and meta.get("backend") == "raycast":
        return "RGB unavailable: the raycast backend only sees terrain.\nUse --depth_backend rtx."
    return "RGB is off.\nSet env.depth.show_rgb=true (rtx backend)."


def run(directory: str) -> None:
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("Go2 camera feed")
    top = ttk.Frame(root, padding=6)
    top.pack(fill="x")
    ttk.Label(top, text="Robot:").pack(side="left")
    choice = tk.StringVar()
    dropdown = ttk.Combobox(top, textvariable=choice, state="readonly", width=12)
    dropdown.pack(side="left", padx=6)
    status = tk.StringVar(value=status_text(None, None, time.time()))
    ttk.Label(top, textvariable=status).pack(side="left", padx=12)
    legend = tk.StringVar()
    ttk.Label(root, textvariable=legend, padding=(6, 0, 6, 4)).pack(anchor="w")

    panes = ttk.Frame(root, padding=6)
    panes.pack()
    views = {}
    for column, name in enumerate(("RGB", "Depth")):
        ttk.Label(panes, text=name).grid(row=0, column=column)
        label = ttk.Label(panes, anchor="center", justify="center")
        label.grid(row=1, column=column, padx=4)
        views[name] = label
    photos: dict[str, tk.PhotoImage] = {}
    state = {"num_envs": 0, "chosen": None, "drawn": None}
    arrivals: list[float] = []

    def show(name: str, image: bytes | None, shape: tuple[int, int], placeholder: str = "") -> None:
        label = views[name]
        if image is None:
            label.configure(image="", text=placeholder, width=40)
            photos.pop(name, None)
            return
        scale = max(1, TARGET_WIDTH_PX // shape[1])
        photos[name] = tk.PhotoImage(data=to_ppm(image, shape[1], shape[0], scale), format="PPM")
        label.configure(image=photos[name], text="", width=0)

    def on_pick(_event=None) -> None:
        env = env_from_label(choice.get())
        state["chosen"] = env
        cf.write_selection(directory, env)

    dropdown.bind("<<ComboboxSelected>>", on_pick)

    def tick() -> None:
        meta, frame = cf.read_meta(directory), cf.read_frame(directory)
        if meta is not None and meta["num_envs"] != state["num_envs"]:
            state["num_envs"] = meta["num_envs"]
            dropdown.configure(values=env_labels(meta["num_envs"]))
        now = time.time()
        if frame is not None and meta is not None and is_new_frame(frame, state["drawn"]):
            state["drawn"] = (frame["env"], frame["step"])
            arrivals.append(now)
            del arrivals[: max(0, len(arrivals) - 200)]
            if state["chosen"] is None or state["chosen"] == frame["env"]:
                choice.set(f"env {frame['env']}")
                state["chosen"] = frame["env"]
            show("Depth", cf.colorize_depth(frame["depth"], meta["near"], meta["far"]), frame["shape"])
            show("RGB", frame["rgb"], frame["shape"], rgb_placeholder(meta))
        status.set(status_text(meta, frame, now, frame_rate(arrivals, now) if arrivals else None))
        legend.set(depth_legend(meta))
        root.after(POLL_MS, tick)

    tick()
    root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--camera_feed_dir", default=cf.DEFAULT_DIR, help="Folder the simulator publishes to.")
    run(parser.parse_args().camera_feed_dir)


if __name__ == "__main__":
    main()
