import io
from pathlib import Path
import tempfile
import threading
import time
import unittest
import zipfile

import cv2
import numpy as np

from project7 import data
from project7.recovery import Recovery
from project7.vehicle import LEASE, MAX_FRAME_AGE, open_vehicle, wheel_values


class Project7Tests(unittest.TestCase):
    def test_optional_points_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            img = np.zeros((40, 60, 3), dtype=np.uint8)
            _, jpeg = cv2.imencode(".jpg", img)
            data.save_sample(root / "capture", "free", img.shape, jpeg.tobytes(), (.5, .5))
            img[:12] = 255
            _, jpeg = cv2.imencode(".jpg", img)
            data.save_sample(root / "capture", "blocked", img.shape, jpeg.tobytes())
            archive = data.pack(root / "capture", root / "dataset.zip")
            imported = data.unpack(archive.read_bytes(), root / "imported")
            rows = dict((label, path) for path, label in data.samples(imported))
            self.assertIsNotNone(data.read_point(rows[0], 60, 40))
            self.assertIsNone(data.read_point(rows[1], 60, 40))

    def test_unmarked_batch_trains_classification_only(self):
        import torch
        from project7.train import loss_for

        output = torch.zeros(2, 4, requires_grad=True)
        labels = torch.tensor([0, 1])
        points = torch.tensor([[0., 0.], [.7, .8]])
        absent = torch.tensor([False, False])
        expected = torch.nn.functional.cross_entropy(output[:, :2], labels)
        self.assertAlmostEqual(loss_for(output, labels, points, absent).item(), expected.item())
        loss_for(output, labels, points, torch.tensor([False, True])).backward()
        self.assertEqual(output.grad[0, 2:].abs().sum().item(), 0)
        self.assertGreater(output.grad[1, 2:].abs().sum().item(), 0)

    def test_zip_rejects_parent_paths(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("../outside.jpg", b"image")
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                data.unpack(buffer.getvalue(), folder)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_trim_increases_correct_side_and_caps_output(self):
        self.assertEqual(wheel_values("forward", .2, 0), (.2, .2))
        left, right = wheel_values("forward", .2, -.5)
        self.assertAlmostEqual(left, .2)
        self.assertAlmostEqual(right, .3)
        self.assertLessEqual(max(wheel_values("forward", .3, .5)), .4)

    def test_manual_lease_expires_without_input(self):
        car = open_vehicle("dummy")
        try:
            deadline = time.monotonic() + 1
            while car.preview is None and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertIsNotNone(car.preview)
            car.move("ArrowUp")
            self.assertGreater(car.robot.left_motor.value, 0)
            car.move(None)
            self.assertEqual(car.robot.left_motor.value, 0)
            car.move("w")
            deadline = time.monotonic() + LEASE + .5
            while car.robot.left_motor.value and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertEqual(car.robot.left_motor.value, 0)
        finally:
            self.assertTrue(car.close())

    def test_stuck_inference_stops_even_with_fresh_frames_and_heartbeats(self):
        car = open_vehicle("dummy")
        entered = threading.Event()
        release = threading.Event()

        class Detector:
            calls = 0

            def predict(self, frame):
                self.calls += 1
                if self.calls > 1:
                    entered.set()
                    release.wait(3)
                return .1

        try:
            self.assertTrue(car.start_auto(Detector()))
            self.assertTrue(entered.wait(.6))
            self.assertGreater(car.robot.left_motor.value, 0)
            frame_at = car.frame_at
            deadline = time.monotonic() + MAX_FRAME_AGE + .4
            while car.robot.left_motor.value and time.monotonic() < deadline:
                car.heartbeat()
                time.sleep(.02)
            self.assertGreater(car.frame_at, frame_at)
            self.assertTrue(car.active)
            self.assertEqual(car.robot.left_motor.value, 0)
            self.assertEqual(car.robot.right_motor.value, 0)
            self.assertIn("推論逾時", car.error)
        finally:
            release.set()
            self.assertTrue(car.close())

    def test_recovery_changes_side_and_waits_for_three_clear_frames(self):
        recovery = Recovery()

        def choose(now, blocked):
            return recovery.choose(now, blocked, "left", .2, .18)

        self.assertEqual(choose(0, True), ("left", .18))
        self.assertEqual(choose(1.5, True), (None, 0))
        self.assertEqual(choose(1.8, True), ("right", .12))
        self.assertEqual(choose(1.9, False), (None, 0))
        self.assertEqual(choose(2.0, True), ("right", .12))
        self.assertEqual(choose(2.1, False), (None, 0))
        self.assertEqual(choose(2.2, False), (None, 0))
        self.assertEqual(choose(2.3, False), ("forward", .2))

    def test_persistent_obstacle_stops_autonomous_session(self):
        car = open_vehicle("dummy")

        class Blocked:
            def predict(self, frame):
                return .99

        try:
            self.assertTrue(car.start_auto(Blocked()))
            deadline = time.monotonic() + 5
            directions = set()
            while car.active and time.monotonic() < deadline:
                car.heartbeat()
                if "脫困" in car.recovery_status:
                    direction = car.robot.left_motor.value
                    if direction:
                        directions.add(direction > 0)
                time.sleep(.02)
            self.assertEqual(directions, {True, False})
            self.assertFalse(car.active)
            self.assertEqual(car.error, "脫困失敗，請接手")
            self.assertEqual(car.robot.left_motor.value, 0)
            self.assertEqual(car.robot.right_motor.value, 0)
        finally:
            self.assertTrue(car.close())
