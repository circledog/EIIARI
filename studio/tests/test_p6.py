"""Project 6 regressions without a camera, TensorRT or real motors."""

import base64
import io
import json
import os
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np
from tornado import gen
from tornado.httpclient import HTTPRequest
from tornado.testing import gen_test

from _base import StudioTestCase
from studio import config, params
from studio.hardware import FakeRobot
from studio.runner import Context
from studio.sensors import SensorHub
from studio.tasks.p6_drive import TASK
from studio.tasks.p6_drive import runtime
from studio.tasks.p6_drive import convert


class CaptureTest(StudioTestCase):
    @gen_test(timeout=20)
    async def test_capture_runner_and_pack(self):
        await self.login_async()

        async def request(method, path, body=None):
            headers = {"Cookie": self.cookie_header(), "X-XSRFToken": self.cookies["_xsrf"]}
            result = await self.http_client.fetch(
                HTTPRequest(self.get_url(path), method=method, headers=headers,
                            body=json.dumps(body or {}) if method == "POST" else None),
                raise_error=False)
            return result

        page = await request("GET", "/task/p6_capture")
        self.assertIn(b'p6-empty', page.body)
        self.assertEqual((await request("POST", "/api/p6/photos/pack")).code, 400)
        self.assertEqual((await request("POST", "/api/tasks/p6_capture/start")).code, 200)
        link = self.studio.manager.link_for("p6_capture")
        try:
            for _ in range(20):
                result = await link.command("capture")
                if result["ok"]:
                    break
                await gen.sleep(.05)
            self.assertTrue(result["ok"], result)
            photo = result["result"]
            jpeg = base64.b64decode(photo["jpeg"])
            shape = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape
            invalid = await link.command("save", {"id": photo["id"], "point": [True, .5]})
            self.assertFalse(invalid["ok"])
            marked = await link.command("save", {"id": photo["id"], "point": [1, .5]})
            self.assertTrue(marked["ok"], marked)
            name = marked["result"]["file"]
            self.assertTrue(name.startswith("with_target/xy_%03d_%03d_" %
                                            (shape[1] - 1, round(.5 * (shape[0] - 1)))))
            self.assertEqual((await link.command("save", {"id": photo["id"]}))["result"], marked["result"])
            another = (await link.command("capture"))["result"]
            plain = await link.command("save", {"id": another["id"]})
            counts = json.loads((await request("GET", "/api/p6/photos")).body)["counts"]
            self.assertEqual(counts, {"with_target": 1, "without_target": 1})
            packed = await request("POST", "/api/p6/photos/pack")
            self.assertEqual(packed.code, 200, packed.body)
            token = json.loads(packed.body)["id"]
            data = await request("GET", "/api/p6/photos/pack/" + token)
            with zipfile.ZipFile(io.BytesIO(data.body)) as archive:
                self.assertEqual(archive.read("project6_photos/" + name), jpeg)
                self.assertIn("project6_photos/" + plain["result"]["file"], archive.namelist())
            root = config.home_dir("recordings", "p6_capture", "with_target")
            with open(os.path.join(root, "xy_corrupt.jpg"), "wb") as handle:
                handle.write(b"broken jpeg")
            self.assertEqual((await request("POST", "/api/p6/photos/pack")).code, 400)
        finally:
            await self.studio.manager.stop_task()


class CarPagesTest(StudioTestCase):
    CONFIG = {"role": "car"}

    def test_no_car_training_page(self):
        self.login()
        headers = {"Cookie": self.cookie_header()}
        lane = self.fetch("/task/lane_follow", headers=headers)
        self.assertNotIn(b"/lane/training", lane.body)
        self.assertEqual(self.fetch("/lane/training", headers=headers).code, 409)
        drive = self.fetch("/task/p6_drive", headers=headers)
        self.assertIn(b"p6-convert", drive.body)


class DriveTest(unittest.TestCase):
    def test_control_modes_and_closure_interlock(self):
        class Camera:
            kind = "camera"
            source = object()

        class Detector:
            def detect(self, frame, confidence):
                if blocked[0]:
                    return np.array([[0, 0, 150, 40]]), np.array([.9]), np.array([3])
                return np.empty((0, 4)), np.empty(0), np.empty(0)

            def close(self):
                pass

        blocked = [False]
        robot = FakeRobot()
        hub = SensorHub()
        hub.add(Camera())
        values = params.defaults(TASK["params"])
        ctx = Context(TASK, values, {"role": "car"}, robot, {"kind": "jetbot"}, hub, lambda *a, **k: None)
        frame = np.zeros((224, 224, 3), np.uint8)
        lines = np.array([[60, 479, 240, 240], [580, 479, 400, 240]])
        with patch.object(runtime, "TRT_YOLO", return_value=Detector()), \
                patch.object(runtime.os.path, "isfile", return_value=True), \
                patch.object(runtime.os.path, "getsize", return_value=1), \
                patch.object(runtime.road, "get_average_lines", return_value=lines):
            worker = runtime.Runtime(ctx)
            with self.assertRaisesRegex(ValueError, "preview"):
                worker.command("drive", {"confirmed": True})
            worker.frame_t = time.monotonic()
            worker.step(frame)
            self.assertEqual(robot.left_motor.value, 0)
            worker.command("drive", {"confirmed": True})
            worker.step(frame)
            self.assertEqual(worker.mode, "single")
            worker.update_params({"mode": "dual"})
            worker.step(frame)
            self.assertEqual(worker.mode, "dual")
            self.assertGreater(robot.left_motor.value, 0)
            blocked[0] = True
            worker.update_params({"sign_size_threshold": 300})
            worker.step(frame)
            self.assertTrue(worker.driving)
            self.assertEqual(worker.telemetry()["sign"], "道路封閉（未過尺寸門檻）")
            worker.update_params({"sign_size_threshold": 50})
            worker.step(frame)
            self.assertEqual(worker.telemetry()["sign"], "道路封閉")
            self.assertFalse(worker.driving)
            self.assertEqual(robot.left_motor.value, 0)
            self.assertEqual(robot.right_motor.value, 0)
            with self.assertRaisesRegex(ValueError, "closure"):
                worker.command("drive", {"confirmed": True})
            worker.close()

    def test_all_four_sign_actions(self):
        road = runtime.road
        box = [[0, 0, 100, 40]]
        for category, expected, pause in ((0, "stop", 2), (1, "rail", 5),
                                          (2, "pedestrian", 0), (3, "blocked", 0)):
            with self.subTest(category=category):
                state = road.reset_actions()
                left, right, status = road.apply_signs(.2, .1, box, [category], 416, 10, state)
                self.assertEqual(status, expected)
                if expected == "pedestrian":
                    self.assertAlmostEqual(left, .14)
                    self.assertAlmostEqual(right, .07)
                else:
                    self.assertEqual((left, right), (0, 0))
                if pause:
                    self.assertEqual(state["pause_until"], 10 + pause)
                self.assertEqual(state["blocked"], expected == "blocked")

    def test_convert_keeps_existing_engine_when_validation_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = os.path.join(folder, "active.engine")
            with open(engine, "wb") as handle:
                handle.write(b"previous")

            def build(argv, check):
                destination = next(arg.split("=", 1)[1] for arg in argv if arg.startswith("--saveEngine="))
                self.assertTrue(destination.endswith(".engine"))
                with open(destination, "wb") as handle:
                    handle.write(b"new")

            with patch.object(convert.subprocess, "run", side_effect=build), \
                    patch.object(convert, "TRT_YOLO", side_effect=ValueError("invalid shape")):
                with self.assertRaisesRegex(ValueError, "invalid shape"):
                    convert.main("trtexec", "source.onnx", engine)
            with open(engine, "rb") as handle:
                self.assertEqual(handle.read(), b"previous")
            self.assertEqual(os.listdir(folder), ["active.engine"])
