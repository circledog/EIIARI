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
    job_kind = "p6_convert"
    project = "Project 6"
    model_path = staticmethod(model_path)

    def active_job(self):
        return next((job for job in self.studio.manager.jobs.jobs.values()
                     if job.kind == self.job_kind and job.status in ("queued", "running")), None)

    def extra_status(self):
        return {}

    @api_auth
    def get(self):
        job = self.active_job()
        last = next((j for j in self.studio.manager.jobs.describe() if j["kind"] == self.job_kind), None)
        engine = self.model_path("active.engine")
        self.write_json({"car": self.studio.role == "car", "converter": bool(converter()),
                         "missing_modules": missing_modules(),
                         "source": os.path.isfile(self.model_path("source.onnx")),
                         "engine": os.path.isfile(engine) and os.path.getsize(engine) > 0,
                         "busy": bool(job), "job": job.to_dict() if job else last, **self.extra_status()})

    def check_available(self):
        if self.studio.role != "car":
            raise tornado.web.HTTPError(409, self.project + " conversion is only available on the car")
        if self.active_job():
            raise tornado.web.HTTPError(409, "A " + self.project + " conversion is already queued or running")

    @api_auth
    def post(self):
        self.check_available()
        files = self.request.files.get("model", [])
        if len(files) != 1 or not files[0]["filename"].lower().endswith(".onnx"):
            raise tornado.web.HTTPError(400, "Choose one " + self.project + " ONNX file")
        data = files[0]["body"]
        if not data or len(data) > MAX_UPLOAD:
            raise tornado.web.HTTPError(400, "The ONNX file must be between 1 byte and 32 MiB")
        ok, message = self.studio.manager.resources.quota_ok("models", len(data) / 1e6, max_age=0)
        if not ok:
            raise tornado.web.HTTPError(409, message)
        target = self.model_path("source.onnx")
        try:
            with open(target + ".part", "wb") as handle:
                handle.write(data)
            os.replace(target + ".part", target)
        finally:
            if os.path.exists(target + ".part"):
                os.remove(target + ".part")
        self.write_json({"uploaded": True})


class ConvertApi(ModelApi):
    def convert_command(self, binary, source):
        return [sys.executable, "-m", "studio.tasks.p6_drive.convert",
                binary, source, self.model_path("active.engine")]

    @api_auth
    def post(self):
        self.check_available()
        binary = converter()
        if not binary:
            raise tornado.web.HTTPError(409, "trtexec was not found in the Studio container")
        missing = missing_modules()
        if missing:
            raise tornado.web.HTTPError(409, "Missing Python modules: " + ", ".join(missing))
        source = self.model_path("source.onnx")
        if not os.path.isfile(source):
            raise tornado.web.HTTPError(400, "Upload a " + self.project + " ONNX file first")
        ok, message = self.studio.manager.resources.quota_ok("models", 32, max_age=0)
        if not ok:
            raise tornado.web.HTTPError(409, message)
        job = self.studio.manager.jobs.submit(
            self.project + " TensorRT", self.convert_command(binary, source),
            cwd=REPO, kind=self.job_kind, needs_device_free=True, user=self.current_user)
        self.write_json({"job": job.to_dict()})


HANDLERS = [(r"/api/p6/model", ModelApi), (r"/api/p6/model/convert", ConvertApi)]
