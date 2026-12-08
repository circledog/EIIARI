"""Authenticated dataset counts, validation and ZIP download."""

from collections import Counter
import os
import shutil
import time
import uuid
import zipfile

from tornado.ioloop import IOLoop
import tornado.web

from studio import config
from studio.server import BaseHandler, api_auth
from project6 import photo_storage as storage


def photo_root():
    return config.home_dir("recordings", "p6_capture")


def pack(root, path):
    import cv2

    photos = list(storage.samples(root))
    if not photos:
        raise ValueError("Dataset is empty")
    size = sum(os.path.getsize(p) + 256 for _, _, p in photos)
    if shutil.disk_usage(os.path.dirname(path)).free < size + config.BUDGET_MB["disk_reserve"] * 1000000:
        raise ValueError("Not enough space to package the dataset")
    with zipfile.ZipFile(path, "x", zipfile.ZIP_STORED) as archive:
        for kind in storage.KINDS:
            archive.writestr("project6_photos/" + kind + "/", "")
        for kind, name, source in photos:
            image = cv2.imread(source)
            if image is None:
                raise ValueError("Unreadable image: " + name)
            if kind == "with_target":
                point = storage.TARGET.fullmatch(name)
                if (not point or int(point[1]) >= image.shape[1] or
                        int(point[2]) >= image.shape[0]):
                    raise ValueError("Invalid target label: " + name)
            archive.write(source, "project6_photos/" + kind + "/" + name)


class CountsApi(BaseHandler):
    @api_auth
    def get(self):
        counts = Counter(kind for kind, _, _ in storage.samples(photo_root()))
        self.write_json({"counts": {kind: counts[kind] for kind in storage.KINDS}})


class PackApi(BaseHandler):
    task_id = "p6_capture"
    pack = staticmethod(pack)
    root = staticmethod(photo_root)

    @api_auth
    async def post(self):
        manager = self.studio.manager
        if getattr(manager, self.task_id + "_packing", False):
            raise tornado.web.HTTPError(409, "A dataset is already being packaged")
        folder = config.home_dir("exports", self.task_id)
        token = uuid.uuid4().hex
        path = os.path.join(folder, token + ".zip")
        setattr(manager, self.task_id + "_packing", True)
        try:
            for old in os.scandir(folder):
                if old.name.endswith(".zip") and time.time() - old.stat().st_mtime > 3600:
                    os.remove(old.path)
            await IOLoop.current().run_in_executor(None, self.pack, self.root(), path)
        except (OSError, ValueError) as exc:
            if os.path.isfile(path):
                os.remove(path)
            raise tornado.web.HTTPError(400, str(exc))
        finally:
            setattr(manager, self.task_id + "_packing", False)
        self.write_json({"id": token})


class DownloadApi(BaseHandler):
    task_id = "p6_capture"
    filename = "project6_photos.zip"

    @api_auth
    async def get(self, token):
        path = config.home_file("exports", self.task_id, token + ".zip")
        if not os.path.isfile(path):
            raise tornado.web.HTTPError(404, "Package expired; rebuild it")
        self.set_header("Content-Type", "application/zip")
        self.set_header("Content-Disposition", 'attachment; filename="%s"' % self.filename)
        self.set_header("Content-Length", os.path.getsize(path))
        try:
            with open(path, "rb") as handle:
                while True:
                    data = handle.read(1 << 20)
                    if not data:
                        break
                    self.write(data)
                    await self.flush()
        except tornado.iostream.StreamClosedError:
            return
        finally:
            if os.path.isfile(path):
                os.remove(path)


HANDLERS = [
    (r"/api/p6/photos", CountsApi),
    (r"/api/p6/photos/pack", PackApi),
    (r"/api/p6/photos/pack/([a-f0-9]{32})", DownloadApi),
]
