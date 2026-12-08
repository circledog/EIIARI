"""Upload Project 7 ONNX and queue JetBot TensorRT conversion."""

import sys

from studio import config
from studio.tasks.p6_drive.web import ConvertApi, ModelApi


class Model(ConvertApi):
    job_kind = "p7_convert"
    project = "Project 7"

    @staticmethod
    def model_path(name):
        return config.home_file("models", "p7_drive", name)

    def convert_command(self, binary, source):
        return [sys.executable, "-m", "project7.tensorrt", "--trtexec", binary,
                "--onnx", source, "--engine", self.model_path("active.engine")]


class Upload(Model):
    post = ModelApi.post


HANDLERS = [(r"/api/p7/model", Upload), (r"/api/p7/model/convert", Model)]
