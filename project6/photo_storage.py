"""Project 6 image layout and Project 4-compatible target filenames."""

import math
import os
import re

KINDS = ("with_target", "without_target")
TOKEN = re.compile(r"[a-f0-9]{32}")
TARGET = re.compile(r"xy_(\d{3,})_(\d{3,})_([a-f0-9]{32})\.jpg")


def samples(root):
    for kind in KINDS:
        folder = os.path.join(root, kind)
        if os.path.isdir(folder):
            for name in sorted(os.listdir(folder)):
                if name.endswith(".jpg"):
                    path = os.path.join(folder, name)
                    if os.path.isfile(path) and not os.path.islink(path):
                        yield kind, name, path


def filename(token, shape, point=None):
    if not isinstance(token, str) or not TOKEN.fullmatch(token):
        raise ValueError("Invalid capture identifier")
    if point is None:
        return KINDS[1], token + ".jpg"
    if (not isinstance(point, (list, tuple)) or len(point) != 2 or
            any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                for v in point)):
        raise ValueError("Target must contain two normalized image coordinates")
    height, width = shape[:2]
    x, y = round(point[0] * (width - 1)), round(point[1] * (height - 1))
    return KINDS[0], "xy_%03d_%03d_%s.jpg" % (x, y, token)


def save(root, token, shape, jpeg, point=None):
    kind, name = filename(token, shape, point)
    folder = os.path.join(root, kind)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    temporary = path + ".part"
    try:
        with open(temporary, "wb") as handle:
            handle.write(jpeg)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return os.path.join(kind, name)
