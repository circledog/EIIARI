"""Model upload and queued TensorRT conversion for Project 6."""

from importlib.util import find_spec
import os
import shutil
import sys

import tornado.web

from studio import config
from studio.server import BaseHandler, api_auth

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
TRTEXEC = "/usr/src/tensorrt/bin/trtexec"
MAX_UPLOAD = 32 << 20


def converter():
    if os.access(TRTEXEC, os.X_OK) and os.path.isfile(TRTEXEC):
        return TRTEXEC
    return shutil.which("trtexec")


def missing_modules():
    return [name for name in ("tensorrt", "pycuda") if find_spec(name) is None]


def model_path(name):
    return config.home_file("models", "p6_drive", name)


class ModelApi(BaseHandler):
    def active_job(self):
        return next((job for job in self.studio.manager.jobs.jobs.values()
                     if job.kind == "p6_convert" and job.status in ("queued", "running")), None)

    @api_auth
    def get(self):
        job = self.active_job()
        last = next((j for j in self.studio.manager.jobs.describe() if j["kind"] == "p6_convert"), None)
        engine = model_path("active.engine")
        self.write_json({"car": self.studio.role == "car", "converter": bool(converter()),
                         "missing_modules": missing_modules(),
                         "source": os.path.isfile(model_path("source.onnx")),
                         "engine": os.path.isfile(engine) and os.path.getsize(engine) > 0,
                         "busy": bool(job), "job": job.to_dict() if job else last})

    def check_available(self):
        if self.studio.role != "car":
            raise tornado.web.HTTPError(409, "Project 6 conversion is only available on the car")
        if self.active_job():
            raise tornado.web.HTTPError(409, "A Project 6 conversion is already queued or running")

    @api_auth
    def post(self):
        self.check_available()
        files = self.request.files.get("model", [])
        if len(files) != 1 or not files[0]["filename"].lower().endswith(".onnx"):
            raise tornado.web.HTTPError(400, "Choose one Project 6 ONNX file")
        data = files[0]["body"]
        if not data or len(data) > MAX_UPLOAD:
            raise tornado.web.HTTPError(400, "The ONNX file must be between 1 byte and 32 MiB")
        ok, message = self.studio.manager.resources.quota_ok("models", len(data) / 1e6, max_age=0)
        if not ok:
            raise tornado.web.HTTPError(409, message)
        target = model_path("source.onnx")
        try:
            with open(target + ".part", "wb") as handle:
                handle.write(data)
            os.replace(target + ".part", target)
        finally:
            if os.path.exists(target + ".part"):
                os.remove(target + ".part")
        self.write_json({"uploaded": True})


class ConvertApi(ModelApi):
    @api_auth
    def post(self):
        self.check_available()
        binary = converter()
        if not binary:
            raise tornado.web.HTTPError(409, "trtexec was not found in the Studio container")
        missing = missing_modules()
        if missing:
            raise tornado.web.HTTPError(409, "Missing Python modules: " + ", ".join(missing))
        source = model_path("source.onnx")
        if not os.path.isfile(source):
            raise tornado.web.HTTPError(400, "Upload a Project 6 ONNX file first")
        ok, message = self.studio.manager.resources.quota_ok("models", 32, max_age=0)
        if not ok:
            raise tornado.web.HTTPError(409, message)
        job = self.studio.manager.jobs.submit(
            "Project 6 TensorRT", [sys.executable, "-m", "studio.tasks.p6_drive.convert",
                                   binary, source, model_path("active.engine")],
            cwd=REPO, kind="p6_convert", needs_device_free=True, user=self.current_user)
        self.write_json({"job": job.to_dict()})


HANDLERS = [(r"/api/p6/model", ModelApi), (r"/api/p6/model/convert", ConvertApi)]
