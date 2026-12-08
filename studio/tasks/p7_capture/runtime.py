"""Manual collection with bounded motor commands and optional target labels."""

import os
import time

from project6 import photo_storage
from project7.data import CLASSES
from project7.vehicle import KEYS, LEASE, wheel_values
from studio.tasks.p6_capture.runtime import Runtime as PhotoRuntime


class Runtime(PhotoRuntime):
    MOTION_COMMANDS = ("move",)

    def safety_timeout(self):
        return LEASE

    def stop_motion(self, code, detail=None):
        self.stop_drive(code, detail=detail)

    def command(self, name, args):
        if name == "stop":
            self.stop_drive("button")
            return {}
        if name == "capture":
            self.stop_drive("capture")
        if name != "move":
            return super().command(name, args)
        key = args.get("key")
        power, trim = float(args.get("power", .15)), float(args.get("trim", 0))
        if key not in KEYS or not .03 <= power <= .30 or not -.5 <= trim <= .5:
            raise ValueError("Invalid manual controls")
        with self.lock:
            now = time.monotonic()
            if self.ctx.robot_info["kind"] != "jetbot" or now - self.frame_t > LEASE:
                raise ValueError("需要實體馬達與最新的相機影像")
            left, right = wheel_values(KEYS[key], power, trim)
            self.ctx.robot.left_motor.value = left
            self.ctx.robot.right_motor.value = right
            self.driving, self.last_ok = True, now
        return {}

    def save_photo(self, token, shape, jpeg, args):
        label = args.get("label")
        if label not in CLASSES:
            raise ValueError("請選擇可通行或有障礙")
        result = photo_storage.save(os.path.join(self.root, label), token, shape, jpeg, args.get("point"))
        return label + "/" + result

    def telemetry(self):
        return dict(super().telemetry(), motors_ready=self.ctx.robot_info["kind"] == "jetbot")
