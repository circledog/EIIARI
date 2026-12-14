"""Project 7 classifier and recovery under the Studio safety watchdog."""

from pathlib import Path
import time

from project7.recovery import Recovery
from project7.tensorrt import Classifier
from project7.team_drive import TeamDrive
from project7.vehicle import MAX_FRAME_AGE, wheel_values
from studio import config
from studio.camloop import CameraLoopRuntime


class Runtime(CameraLoopRuntime):
    MOTION_COMMANDS = ("drive",)

    def __init__(self, ctx):
        super().__init__(ctx)
        engine = Path(config.home_file("models", "p7_drive", "active.engine"))
        self.mode = ctx.params.get("mode", "binary")
        if self.mode == "binary" and (not engine.is_file() or not engine.stat().st_size):
            raise ValueError("請先在 JetBot 轉換 Project 7 ONNX")
        if self.camera is None:
            raise ValueError("相機無法開啟")
        self.detector = (Classifier(engine) if self.mode == "binary"
                         else TeamDrive(engine.parent / "team_models", self.mode))
        self.recovery = Recovery()
        self.preview_t = self.generation = self.turn_deadline = 0
        self.score = None
        self.status = "preview"

    def safety_timeout(self):
        return MAX_FRAME_AGE

    def stop_motion(self, code, detail=None):
        self.stop_drive(code, detail=detail)

    def stop_drive(self, code, fault=False, detail=None):
        with self.lock:
            self.generation += 1
            self.turn_deadline = 0
            self.status = code
            super().stop_drive(code, fault, detail)

    def command(self, name, args):
        if name == "stop":
            self.stop_drive("button")
            return {}
        if name != "drive":
            raise ValueError("Unknown drive command")
        with self.lock:
            now = time.monotonic()
            if (self.driving or args.get("confirmed") is not True or
                    self.ctx.robot_info["kind"] != "jetbot" or
                    now - self.preview_t > MAX_FRAME_AGE):
                raise ValueError("請確認跑道、實體馬達和即時推論預覽")
            self.generation += 1
            self.recovery = Recovery()
            if self.mode != "binary":
                self.detector.reset()
            self.status = "driving"
            self.driving, self.last_ok = True, now
        return {}

    def step(self, frame):
        taken = self.frame_t
        with self.lock:
            generation = self.generation
        score = self.detector.predict(frame) if self.mode == "binary" else self.detector.observe(frame, taken)
        if self.mode == "binary" and not 0 <= score <= 1:
            raise ValueError("Invalid blocked score")
        now = time.monotonic()
        with self.lock:
            if now - taken <= MAX_FRAME_AGE:
                self.preview_t = now
                self.score = score if self.mode == "binary" else None
                if self.driving and generation == self.generation:
                    if now - self.last_ok > MAX_FRAME_AGE:
                        self.stop_drive("watchdog", fault=True)
                    else:
                        self.apply_score(now, score)
        self.slot.put(frame)
        return {"detect": now - taken}

    def apply_score(self, now, score):
        p = self.ctx.params
        if self.mode != "binary":
            wheels, status, fault = self.detector.command(score, now, p["power"], p["threshold"], p["turn"])
            if fault:
                self.stop_drive(status)
                return
            self.ctx.robot.left_motor.value, self.ctx.robot.right_motor.value = wheels
            self.turn_deadline = self.detector.turn_deadline
            self.last_ok, self.status = now, status
            return
        direction, power = self.recovery.choose(
            now, score >= p["threshold"], p["direction"], p["power"], p["turn"])
        if self.recovery.failed:
            self.stop_drive(self.recovery.status)
            return
        self.turn_deadline = self.recovery.turn_until if direction in ("left", "right") else 0
        left, right = wheel_values(direction, power, 0) if direction else (0, 0)
        self.ctx.robot.left_motor.value = left
        self.ctx.robot.right_motor.value = right
        self.last_ok = now
        self.status = self.recovery.status or "driving"

    def check_motion_deadline(self, now):
        if self.turn_deadline and now >= self.turn_deadline:
            self.ctx.robot.stop()
            self.turn_deadline = 0

    def telemetry(self):
        return dict(self.stats, driving=self.driving, status=self.status, score=self.score,
                    motors_ready=self.ctx.robot_info["kind"] == "jetbot",
                    preview_ready=bool(self.preview_t and time.monotonic() - self.preview_t < MAX_FRAME_AGE))
