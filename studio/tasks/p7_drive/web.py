"""Upload Project 7 ONNX and queue JetBot TensorRT conversion."""

from pathlib import Path
import sys

from studio import config
from studio.tasks.p6_drive.web import ConvertApi, ModelApi


class Model(ConvertApi):
    job_kind = "p7_convert"
    project = "Project 7"

    @staticmethod
    def model_path(name):
        return config.home_file("models", "p7_drive", name)

    def extra_status(self):
        root = Path(self.model_path("active.engine")).parent / "team_models"
        objects = root / "objects" / "best_nano.engine"
        lane = root / "lane" / "best_steering_model_xy_trt.pth"
        has_objects = objects.is_file() and objects.stat().st_size > 0
        return {"team_objects": has_objects,
                "team_lane": has_objects and lane.is_file() and lane.stat().st_size > 0}

    def convert_command(self, binary, source):
        return [sys.executable, "-m", "project7.tensorrt", "--trtexec", binary,
                "--onnx", source, "--engine", self.model_path("active.engine")]


class Upload(Model):
    post = ModelApi.post


HANDLERS = [(r"/api/p7/model", Upload), (r"/api/p7/model/convert", Model)]
