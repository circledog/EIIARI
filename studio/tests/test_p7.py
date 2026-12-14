"""Project 7 Studio capture and model routing without JetBot hardware."""

import io
import json
import zipfile

from tornado import gen
from tornado.httpclient import HTTPRequest
from tornado.testing import gen_test

from _base import StudioTestCase


class Project7StudioTests(StudioTestCase):
    @gen_test(timeout=20)
    async def test_collect_two_classes_and_export(self):
        await self.login_async()
        headers = {"Cookie": self.cookie_header(), "X-XSRFToken": self.cookies["_xsrf"]}

        async def request(method, path):
            return await self.http_client.fetch(HTTPRequest(
                self.get_url(path), method=method, headers=headers,
                body="{}" if method == "POST" else None), raise_error=False)

        page = await request("GET", "/task/p7_capture")
        self.assertIn(b'p7-pad', page.body)
        self.assertEqual((await request("POST", "/api/p7/photos/pack")).code, 400)
        response = await request("POST", "/api/tasks/p7_capture/start")
        self.assertEqual(response.code, 200, response.body)
        link = self.studio.manager.link_for("p7_capture")
        try:
            for _ in range(20):
                reply = await link.command("capture")
                if reply["ok"]:
                    break
                await gen.sleep(.05)
            self.assertTrue(reply["ok"], reply)
            for label, point in (("free", [.3, .5]), ("blocked", None)):
                reply = await link.command("save", {
                    "id": reply["result"]["id"], "label": label, "point": point})
                self.assertTrue(reply["ok"], reply)
                self.assertTrue(reply["result"]["file"].startswith(label + "/"))
                reply = await link.command("capture")
            counts = await request("GET", "/api/p7/photos")
            self.assertEqual(json.loads(counts.body)["counts"], {"free": 1, "blocked": 1})
            response = await request("POST", "/api/p7/photos/pack")
            self.assertEqual(response.code, 200, response.body)
            token = json.loads(response.body)["id"]
            archive = await request("GET", "/api/p7/photos/pack/" + token)
            with zipfile.ZipFile(io.BytesIO(archive.body)) as bundle:
                self.assertTrue(any(name.startswith("free/with_target/xy_") for name in bundle.namelist()))
                self.assertTrue(any(name.startswith("blocked/without_target/") for name in bundle.namelist()))
        finally:
            await self.studio.manager.stop_task()

    def test_model_status_is_separate_from_project6(self):
        self.login()
        model = self.fetch("/api/p7/model", headers={"Cookie": self.cookie_header()})
        self.assertEqual(model.code, 200)
        self.assertFalse(json.loads(model.body)["car"])


class Project7CarPageTests(StudioTestCase):
    CONFIG = {"role": "car"}

    def test_drive_page_has_conversion_without_manual_controls(self):
        self.login()
        page = self.fetch("/task/p7_drive", headers={"Cookie": self.cookie_header()})
        self.assertEqual(page.code, 200)
        self.assertIn(b'p6-convert', page.body)
        self.assertNotIn(b'p7-pad', page.body)


class Project7DriveTests(StudioTestCase):
    def test_blocked_recovery_and_expired_turn(self):
        import time
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        from studio import config
        from studio.hardware import FakeRobot
        from studio.tasks.p7_drive.runtime import Runtime

        path = Path(config.home_file("models", "p7_drive", "active.engine"))
        path.write_bytes(b"fake engine")
        self.addCleanup(path.unlink)
        robot = FakeRobot()
        ctx = SimpleNamespace(
            sensors={"camera": SimpleNamespace(source=object())},
            robot=robot, robot_info={"kind": "jetbot"},
            params={"threshold": .50, "direction": "left", "power": .15, "turn": .17},
            emit=lambda *a, **kw: None)
        with patch("studio.tasks.p7_drive.runtime.Classifier"):
            runtime = Runtime(ctx)
        runtime.preview_t = now = time.monotonic()
        with self.assertRaises(ValueError):
            runtime.command("drive", {"confirmed": False})
        runtime.command("drive", {"confirmed": True})
        runtime.apply_score(now, .9)
        self.assertLess(robot.left_motor.value, 0)
        runtime.apply_score(now + 1.6, .9)
        self.assertEqual(robot.left_motor.value, 0)
        runtime.apply_score(now + 1.9, .9)
        self.assertGreater(robot.left_motor.value, 0)
        runtime.check_motion_deadline(now + 2.7)
        self.assertEqual(robot.left_motor.value, 0)
        runtime.apply_score(now + 2.7, .9)
        runtime.apply_score(now + 3.0, .9)
        self.assertLess(robot.left_motor.value, 0)
        runtime.apply_score(now + 3.8, .9)
        self.assertFalse(runtime.driving)
        self.assertEqual(runtime.status, "脫困失敗，請接手")
        self.assertEqual(robot.right_motor.value, 0)
