# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""extract_realsense_bag.py: a realsense-viewer ROS 2 recording (.db3) -> depth frames in metres and the stream's settings.

The tests build a small ROS 2 bag with the same layout realsense-viewer writes (CDR strings, PNG-compressed 16-bit depth),
so they need neither a camera nor the recording.
"""

import os
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
TOOLS = os.path.join(SRC, "deploy", "tools")
sys.path.insert(0, TOOLS)
import extract_realsense_bag as eb  # noqa: E402

DEPTH_TOPIC = "/device_0/sensor_0/Depth_0/image/data/compressedDepth"
META_TOPIC = "/device_0/sensor_0/Depth_0/image/metadata"
H, W = 6, 8


def cdr_string(text: str) -> bytes:
    raw = text.encode() + b"\x00"
    return b"\x00\x01\x00\x00" + struct.pack("<I", len(raw)) + raw


def cdr_compressed_depth(png: bytes, config_header: bool = True) -> bytes:
    """sensor_msgs/CompressedImage as realsense-viewer writes it, with ROS' 12-byte compressedDepth header before the PNG."""
    out = bytearray(b"\x00\x01\x00\x00")
    out += struct.pack("<iI", 0, 123456)  # stamp
    for text in ("Depth", "16UC1; compressedDepth png"):
        raw = text.encode() + b"\x00"
        out += b"\x00" * (-len(out) % 4) + struct.pack("<I", len(raw)) + raw
    payload = (b"\x00\x00\x00\x00" + struct.pack("<ff", 0.0, 0.0) if config_header else b"") + png
    out += b"\x00" * (-len(out) % 4) + struct.pack("<I", len(payload)) + payload
    return bytes(out)


def png16(mm: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", mm.astype(np.uint16))
    assert ok
    return buf.tobytes()


def make_bag(path: str, frames_mm: list[np.ndarray], fps: float = 60.0, **settings):
    s = {"depth_units": "0.001000", "baseline": "49.967598", "laser": "150.000000", "emitter": "1.000000",
         "preset": "0.000000", **settings}
    c = sqlite3.connect(path)
    c.executescript(
        "create table topics(id integer primary key, name text, type text, serialization_format text,"
        " offered_qos_profiles text);"
        "create table messages(id integer primary key, topic_id integer, timestamp integer, data blob);"
    )
    topics = {
        DEPTH_TOPIC: "sensor_msgs/msg/CompressedImage",
        META_TOPIC: "std_msgs/msg/String",
        "/device_0/info": "std_msgs/msg/String",
        "/device_0/sensor_0/Depth_0/info": "std_msgs/msg/String",
        "/device_0/sensor_0/Depth_0/camera_info": "std_msgs/msg/String",
        "/device_0/sensor_0/option/Depth_Units/value": "std_msgs/msg/String",
        "/device_0/sensor_0/option/Stereo_Baseline/value": "std_msgs/msg/String",
        "/device_0/sensor_0/option/Laser_Power/value": "std_msgs/msg/String",
        "/device_0/sensor_0/option/Emitter_Enabled/value": "std_msgs/msg/String",
        "/device_0/sensor_0/option/Visual_Preset/value": "std_msgs/msg/String",
    }
    ids = {}
    for i, (name, typ) in enumerate(topics.items(), start=1):
        c.execute("insert into topics values (?,?,?,?,?)", (i, name, typ, "cdr", ""))
        ids[name] = i

    def add(topic, t_ns, blob):
        c.execute("insert into messages(topic_id,timestamp,data) values (?,?,?)", (ids[topic], t_ns, blob))

    add("/device_0/info", 0, cdr_string("Name=Intel RealSense D435F;Firmware Version=5.17.0.10;Usb Type Descriptor=2.1"))
    add("/device_0/sensor_0/Depth_0/info", 0, cdr_string(f"encoding=Z16;fps={int(fps)}"))
    add("/device_0/sensor_0/Depth_0/camera_info", 0, cdr_string(
        f"width={W};height={H};fx=240.121826;ppx=3.5;fy=240.121826;ppy=2.5;model=Brown Conrady;coeffs=0,0,0,0,0"))
    add("/device_0/sensor_0/option/Depth_Units/value", 0, cdr_string(s["depth_units"]))
    add("/device_0/sensor_0/option/Stereo_Baseline/value", 0, cdr_string(s["baseline"]))
    add("/device_0/sensor_0/option/Laser_Power/value", 0, cdr_string(s["laser"]))
    add("/device_0/sensor_0/option/Emitter_Enabled/value", 0, cdr_string(s["emitter"]))
    add("/device_0/sensor_0/option/Visual_Preset/value", 0, cdr_string(s["preset"]))
    for k, mm in enumerate(frames_mm):
        t = int(1e9 + k * 1e9 / fps)
        add(DEPTH_TOPIC, t, cdr_compressed_depth(png16(mm)))
        add(META_TOPIC, t, cdr_string(f"Frame number={k};depth_units={s['depth_units']}"))
    c.commit()
    c.close()


def ramp(offset=0):
    return (np.arange(H * W, dtype=np.uint16).reshape(H, W) * 10 + 500 + offset).astype(np.uint16)


class BagTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "rec.db3")

    def test_cdr_string_is_decoded(self):
        self.assertEqual(eb.cdr_string(cdr_string("fps=60")), "fps=60")

    def test_compressed_image_payload_is_found(self):
        fmt, data = eb.cdr_compressed_image(cdr_compressed_depth(png16(ramp())))
        self.assertEqual(fmt, "16UC1; compressedDepth png")
        self.assertIn(b"\x89PNG", data)

    def test_frames_come_back_in_metres_with_zero_for_no_reading(self):
        a, b = ramp(), ramp(7)
        a[0, 0] = 0
        make_bag(self.path, [a, b])
        frames = list(eb.iter_depth_frames(self.path))
        self.assertEqual(len(frames), 2)
        t0, z0 = frames[0]
        self.assertEqual(z0.dtype, np.float32)
        self.assertEqual(z0.shape, (H, W))
        self.assertEqual(float(z0[0, 0]), 0.0)
        np.testing.assert_allclose(z0[1:], a[1:] / 1000.0, rtol=0, atol=1e-6)
        self.assertAlmostEqual(frames[1][0] - t0, 1 / 60, places=6)

    def test_depth_units_other_than_millimetres_are_honoured(self):
        make_bag(self.path, [ramp()], depth_units="0.000100")
        z = next(iter(eb.iter_depth_frames(self.path)))[1]
        np.testing.assert_allclose(z, ramp() * 0.0001, atol=1e-6)

    def test_start_stop_stride(self):
        make_bag(self.path, [ramp(i) for i in range(10)])
        got = [int(round(z[0, 0] * 1000)) - 500 for _, z in eb.iter_depth_frames(self.path, start=2, stop=9, stride=3)]
        self.assertEqual(got, [2, 5, 8])

    def test_info_reports_the_stream_and_device_settings(self):
        make_bag(self.path, [ramp(i) for i in range(5)])
        info = eb.read_info(self.path)
        self.assertEqual((info["width"], info["height"]), (W, H))
        self.assertAlmostEqual(info["fx"], 240.121826, places=4)
        self.assertAlmostEqual(info["ppx"], 3.5)
        self.assertEqual(info["frames"], 5)
        self.assertAlmostEqual(info["measured_fps"], 60.0, places=3)
        self.assertEqual(info["configured_fps"], 60)
        self.assertAlmostEqual(info["depth_units"], 0.001)
        self.assertAlmostEqual(info["baseline_m"], 0.049967598, places=7)
        self.assertEqual(info["laser_power"], 150.0)
        self.assertTrue(info["emitter_enabled"])
        self.assertIn("D435F", info["device"])
        self.assertEqual(info["usb_type"], "2.1")

    def test_horizontal_fov_follows_from_the_intrinsics(self):
        make_bag(self.path, [ramp()])
        info = eb.read_info(self.path)
        want = 2 * np.degrees(np.arctan(W / 2 / info["fx"]))
        self.assertAlmostEqual(info["hfov_deg"], want, places=6)

    def test_a_bag_without_depth_is_refused(self):
        c = sqlite3.connect(self.path)
        c.executescript("create table topics(id integer primary key, name text, type text, serialization_format text,"
                        " offered_qos_profiles text); create table messages(id integer primary key, topic_id integer,"
                        " timestamp integer, data blob);")
        c.commit()
        c.close()
        with self.assertRaises(eb.BagError):
            eb.read_info(self.path)

    def test_a_file_that_is_not_a_bag_is_refused(self):
        with open(self.path, "w") as f:
            f.write("not sqlite")
        with self.assertRaises(eb.BagError):
            eb.read_info(self.path)

    def test_the_bag_is_never_modified(self):
        make_bag(self.path, [ramp()])
        before = os.stat(self.path).st_mtime_ns, os.path.getsize(self.path)
        list(eb.iter_depth_frames(self.path))
        eb.read_info(self.path)
        self.assertEqual((os.stat(self.path).st_mtime_ns, os.path.getsize(self.path)), before)


class CliTests(unittest.TestCase):
    def test_writes_a_compact_npz_and_prints_the_info(self):
        with tempfile.TemporaryDirectory() as tmp:
            bag, out = os.path.join(tmp, "rec.db3"), os.path.join(tmp, "clip.npz")
            make_bag(bag, [ramp(i) for i in range(6)])
            done = subprocess.run([sys.executable, "-B", os.path.join(TOOLS, "extract_realsense_bag.py"), bag,
                                   "--out", out, "--stride", "2"], capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("fx", done.stdout)
            z = np.load(out)
            self.assertEqual(z["depth_mm"].dtype, np.uint16)
            self.assertEqual(z["depth_mm"].shape, (3, H, W))
            self.assertEqual(z["t_s"].shape, (3,))
            self.assertAlmostEqual(float(z["fx"]), 240.121826, places=4)
            self.assertAlmostEqual(float(z["baseline_m"]), 0.049967598, places=7)
            np.testing.assert_array_equal(z["depth_mm"][1], ramp(2))


if __name__ == "__main__":
    unittest.main()
