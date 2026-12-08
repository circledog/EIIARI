"""Project 6 preview and driving under the Studio watchdog."""

import os
import time

import cv2

from project6.yolo11n import road
from project6.yolo11n.control import SteeringController
from project6.yolo11n.control_dual import DUAL_DEFAULTS, DualLookaheadController
from project6.yolo11n.utils.visualization import BBoxVisualization
from project6.yolo11n.utils.yolo import TRT_YOLO
from project6.yolo11n.utils.yolo_classes import CONTROL_CLASS_MAP, get_cls_dict
from studio import config
from studio.camloop import CameraLoopRuntime
from studio.tasks.p6_drive import RANGES


class Runtime(CameraLoopRuntime):
    MOTION_COMMANDS = ("drive",)
    STOPPED_EVENT = "p6_drive.stopped"

    def __init__(self, ctx):
        super().__init__(ctx)
        path = config.home_file("models", "p6_drive", "active.engine")
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            raise ValueError("Convert a Project 6 ONNX model on this car first")
        if self.camera is None:
            raise ValueError("Cannot open the camera: %s" % ctx.sensors.errors.get("camera"))
        self.detector = TRT_YOLO(path, category_num=4, class_map=CONTROL_CLASS_MAP)
        self.visualizer = BBoxVisualization(get_cls_dict(4, CONTROL_CLASS_MAP))
        self.actions = road.reset_actions()
        self.controller = self.mode = None
        self.preview_t, self.left, self.right = 0.0, 0.0, 0.0
        self.generation = 0
        self.status = "preview"
        self.sign = ""

    def safety_timeout(self):
        return 2.0

    def stop_motion(self, code, detail=None):
        self.stop_drive(code, fault=code not in ("shutdown", "task_stop"), detail=detail)

    def stop_drive(self, code, fault=False, detail=None):
        with self.lock:
            self.generation += 1
            self.left = self.right = 0.0
            self.status = code
            super().stop_drive(code, fault, detail)

    def command(self, name, args):
        if name == "stop":
            self.stop_drive("button")
            return {}
        if name != "drive":
            raise ValueError("Unknown drive command")
        with self.lock:
            if self.driving:
                raise ValueError("Already driving")
            if self.actions["blocked"]:
                raise ValueError("Road closure detected; inspect track and restart the task")
            if args.get("confirmed") is not True:
                raise ValueError("Confirm the track is clear before driving")
            if self.ctx.robot_info["kind"] != "jetbot":
                raise ValueError("Real motors are unavailable")
            now = time.monotonic()
            if not self.preview_t or now - self.preview_t > self.safety_timeout():
                raise ValueError("Wait for a current inference preview")
            self.actions = road.reset_actions()
            self.controller = self.mode = None
            self.generation += 1
            self.driving, self.last_ok = True, now
            self.status = "driving"
        return {}

    def step(self, frame):
        started = time.monotonic()
        with self.lock:
            generation = self.generation
            params = dict(self.ctx.params)
        boxes, scores, classes = self.detector.detect(frame, params["confidence"])
        detected = time.monotonic()
        lines = road.get_average_lines(frame, params["lane_input"])
        now = time.monotonic()
        mode = params["mode"]
        far = params["far_fraction"] if mode == "dual" else None
        width = frame.shape[1]
        threshold = params["sign_size_threshold"]
        with self.lock:
            timely = now - self.frame_t <= self.safety_timeout()
            if timely:
                self.preview_t = now
            if self.driving and generation == self.generation and timely:
                self._drive(params, mode, far, lines, boxes, classes, width, now)
                action = self.status
            else:
                selected = road.nearest_sign(boxes, classes, width, threshold, **road.sign_rule(params))
                action = ("stop", "rail", "pedestrian", "blocked")[selected] if selected is not None else None
            self.sign = road.sign_status(boxes, classes, width, threshold, action, **road.sign_rule(params))
            status = self.status
        self.slot.put((frame, boxes, scores, classes, lines, far, mode, status))
        return {"detect": detected - started, "lane": now - detected}

    def _drive(self, params, mode, far, lines, boxes, classes, width, now):
        if mode != self.mode:
            previous = self.controller
            if mode == "dual":
                self.controller = DualLookaheadController(road.LOOKAHEAD_FRACTION)
            else:
                self.controller = SteeringController()
            if previous is not None:
                self.controller.left, self.controller.right = previous.left, previous.right
                self.controller.last_time = previous.last_time
            self.mode = mode
        for name in RANGES:
            if name != "far_fraction" and (mode == "dual" or name not in DUAL_DEFAULTS):
                setattr(self.controller, name, params[name])
        self.controller.min_speed = min(params["min_speed"], params["max_speed"])
        left, right, control_status = road.lane_motor_values(lines, self.controller, now, far)
        left, right, status = road.apply_signs(
            left, right, boxes, classes, width, now, self.actions, params["sign_size_threshold"],
            track_iou=params["track_iou"], track_max_gap=params["track_max_gap"], **road.sign_rule(params))
        if status in ("stop", "rail", "blocked"):
            self.controller.reset()
        if status == "blocked":
            self.stop_drive("blocked")
            return
        cap = params["max_output"]
        self.left, self.right = [max(-cap, min(value, cap)) for value in (left, right)]
        self.ctx.robot.left_motor.value = self.left
        self.ctx.robot.right_motor.value = self.right
        self.last_ok = now
        self.status = control_status if status == "no lane" else status

    def render(self, item, quality):
        frame, boxes, scores, classes, lines, far, mode, status = item
        image = road.draw_lane(frame, lines, far)
        image = self.visualizer.draw_bboxes(image, boxes, scores, classes)
        cv2.putText(image, mode + " / " + status, (5, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (0, 255, 255), 1)
        return super().render(image, quality)

    def telemetry(self):
        return dict(self.stats, driving=self.driving, status=self.status, sign=self.sign,
                    left=self.left, right=self.right, mode=self.ctx.params["mode"],
                    motors_ready=self.ctx.robot_info["kind"] == "jetbot",
                    blocked=self.actions["blocked"],
                    preview_ready=bool(self.preview_t and time.monotonic() - self.preview_t < 2))

    def close(self):
        super().close()
        self.detector.close()
