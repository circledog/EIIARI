"""Authenticated Project 7 dataset export."""

from collections import Counter
from pathlib import Path
import shutil

from project7 import data
from studio import config
from studio.server import BaseHandler, api_auth
from studio.tasks.p6_capture.web import DownloadApi, PackApi


def photo_root():
    return config.home_dir("recordings", "p7_capture")


def pack(root, path):
    rows = data.samples(root)
    if {label for _, label in rows} != {0, 1}:
        raise ValueError("請先採集 free 和 blocked 兩類照片")
    size = sum(p.stat().st_size + 512 for p, _ in rows)
    if shutil.disk_usage(Path(path).parent).free < size + config.BUDGET_MB["disk_reserve"] * 1000000:
        raise ValueError("空間不足，無法打包")
    import cv2

    for image, _ in rows:
        frame = cv2.imread(str(image))
        if frame is None:
            raise ValueError("無法讀取照片：" + image.name)
        height, width = frame.shape[:2]
        data.read_point(image, width, height)
    data.pack(root, path)


class Counts(BaseHandler):
    @api_auth
    def get(self):
        counts = Counter(label for _, label in data.samples(photo_root()))
        self.write_json({"counts": {name: counts[i] for i, name in enumerate(data.CLASSES)}})


class Pack(PackApi):
    task_id = "p7_capture"
    root = staticmethod(photo_root)
    pack = staticmethod(pack)


class Download(DownloadApi):
    task_id = "p7_capture"
    filename = "project7_photos.zip"


HANDLERS = [(r"/api/p7/photos", Counts), (r"/api/p7/photos/pack", Pack),
            (r"/api/p7/photos/pack/([a-f0-9]{32})", Download)]
