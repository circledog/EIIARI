"""Optional five-class detection and CoordConv lane control for Project 7."""
from pathlib import Path

import numpy as np

from project6.yolo11n import road
from .team.runtime.detector import Detector
from .team.runtime.policy import AvoidancePolicy

MODES = ("binary", "objects", "lane_objects")
CLASS_MAP = (0, 2, 1, 3)


class TeamDrive:
    def __init__(self, root, mode):
        root = Path(root)
        self.lane = self.controller = None
        if mode == "lane_objects":
            from .team.road_following.control import SteeringController
            from .team.road_following.deploy import load_predictor, sanity_check

            folder = root / "lane"
            self.lane = load_predictor(folder, True)
            sanity_check(folder, *self.lane, tolerance_px=2.)
            self.controller = SteeringController({"max_dt": .75})
        self.detector = Detector(str(root / "objects" / "best_nano.engine"))
        self.reset()

    def reset(self):
        self.signs = road.reset_actions()
        self.avoidance = AvoidancePolicy(max_age=.75)
        if self.controller is not None:
            self.controller.reset()

    def observe(self, frame, taken):
        # Keep detections below the UI threshold available for live changes.
        detections = self.detector.detect(frame, confidence=.05)
        xy = None
        if self.lane is not None:
            import torch
            from .team.road_following.model import preprocess_bgr

            model, manifest, device = self.lane
            with torch.no_grad():
                xy = model(preprocess_bgr(frame, manifest["coord_channels"], device)).detach().cpu().numpy()[0]
        return detections, xy, taken

    def command(self, observation, now, power, threshold, turning):
        detections, xy, taken = observation
        if not 0 <= now - taken <= .75:
            return (0., 0.), "影格逾時", True

        signs = [(np.asarray(item["box"]) * 416, CLASS_MAP[item["class_id"]])
                 for item in detections if 0 <= item["class_id"] < 4 and item["confidence"] >= threshold]
        boxes, classes = zip(*signs) if signs else ((), ())
        self.avoidance.confidence = threshold
        self.avoidance.turn_speed = turning
        nominal = (power, power)
        lane_status = "ok"
        if self.controller is not None:
            self.controller.config["max_speed"] = power
            self.controller.config["min_speed"] = min(.08, power)
            left, right, lane_status = self.controller.step(xy, now)
            nominal = left, right
        left, right, status = self.avoidance.step(detections, taken, now, nominal)
        left, right, sign = road.apply_signs(left, right, boxes, classes, 416, now, self.signs,
                                            size_mode="width")
        fault = status in ("stale_frame", "turn_timeout", "invalid_detection", "invalid_lane_command")
        if sign == "blocked":
            return (0., 0.), "道路封閉", True
        if sign in ("stop", "rail"):
            self.avoidance.reset()
            return (0., 0.), sign, False
        if fault or lane_status != "ok":
            return (0., 0.), status if fault else lane_status, True
        return (left, right), sign if sign == "pedestrian" else status, False

    @property
    def turn_deadline(self):
        if self.avoidance.turn and self.avoidance.started is not None:
            return self.avoidance.started + self.avoidance.timeout
        return 0

    def close(self):
        self.detector.close()
        self.lane = None
