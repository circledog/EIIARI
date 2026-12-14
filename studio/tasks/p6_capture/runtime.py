"""Capture the exact frame shown in the workspace before choosing its label."""

import base64
from collections import OrderedDict
import time
import uuid

import cv2

from studio.camloop import CameraLoopRuntime
from studio.jobs import ResourceMonitor
from project6 import photo_storage as storage


class Runtime(CameraLoopRuntime):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.drafts = OrderedDict()
        self.root = ctx.data_dir("recordings")
        self.resources = ResourceMonitor()

    def safety_timeout(self):
        return 2.0

    def step(self, frame):
        self.slot.put(frame)
        return {}

    def command(self, name, args):
        if name == "capture":
            frame = self.frame
            if frame is None or time.monotonic() - self.frame_t > 2:
                raise ValueError("Camera has no recent frame")
            for quality in (95, 85, 70, 50):
                ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if ok and encoded.nbytes <= 700000:
                    break
            else:
                raise ValueError("Photo exceeds the capture size limit")
            token = uuid.uuid4().hex
            jpeg = encoded.tobytes()
            self.drafts[token] = (frame.shape, jpeg, None)
            if len(self.drafts) > 8:
                self.drafts.popitem(last=False)
            return {"id": token, "jpeg": base64.b64encode(jpeg).decode("ascii")}
        token = args.get("id")
        if not isinstance(token, str) or token not in self.drafts:
            raise ValueError("Capture expired; take another photo")
        if name == "discard":
            del self.drafts[token]
            return {}
        if name != "save":
            raise ValueError("Unknown photo command")
        shape, jpeg, saved = self.drafts[token]
        if saved is None:
            ok, message = self.resources.quota_ok("recordings", len(jpeg) / 1e6, max_age=0)
            if not ok:
                raise ValueError(message)
            saved = self.save_photo(token, shape, jpeg, args)
            self.drafts[token] = (shape, None, saved)
        return {"file": saved}

    def save_photo(self, token, shape, jpeg, args):
        return storage.save(self.root, token, shape, jpeg, args.get("point"))

    def telemetry(self):
        return {"camera_ready": self.frame is not None and time.monotonic() - self.frame_t <= 2,
                "camera_error": self.ctx.sensors.errors.get("camera"), **self.stats}
