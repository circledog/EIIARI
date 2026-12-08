"""Project 7 binary labels, optional Project 6 target filenames, and ZIP I/O."""
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import uuid
import zipfile

from project6.photo_storage import save as save_photo

CLASSES = ("free", "blocked")
IMAGE_TYPES = (".jpg", ".jpeg", ".png")
TARGET = re.compile(r"^xy_(\d+)_(\d+)_", re.IGNORECASE)
MAX_UPLOAD = 256 * 1024 ** 2
MAX_EXPANDED = 1024 ** 3
MAX_IMAGE = 16 * 1024 ** 2


def save_sample(root, label, shape, jpeg, point=None):
    if label not in CLASSES:
        raise ValueError("Unknown class")
    return save_photo(Path(root) / label, uuid.uuid4().hex, shape, jpeg, point)


def samples(root):
    root = Path(root)
    return [(path, index) for index, label in enumerate(CLASSES)
            for path in sorted((root / label).rglob("*"))
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in IMAGE_TYPES]


def read_point(path, width, height):
    match = TARGET.match(Path(path).name)
    if match is None:
        return None
    x, y = map(int, match.groups())
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("Target outside image: " + str(path))
    return x / max(1, width - 1), y / max(1, height - 1)


def split_samples(root, seed=42):
    """Stratify by class and keep identical image bytes in the same split."""
    import random

    rows = samples(root)
    groups = [{}, {}]
    seen = {}
    for path, label in rows:
        if path.stat().st_size > MAX_IMAGE:
            raise ValueError("Image exceeds 16 MiB: " + str(path))
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in seen and seen[digest] != label:
            raise ValueError("Identical images have conflicting class labels: " + str(path))
        seen[digest] = label
        groups[label].setdefault(digest, []).append((path, label))
    rng = random.Random(seed)
    train, validation = [], []
    for label, group in zip(CLASSES, groups):
        values = list(group.values())
        if len(values) < 2:
            raise ValueError("Need at least two distinct photos for " + label)
        rng.shuffle(values)
        cut = max(1, round(len(values) * .2))
        validation.extend(row for part in values[:cut] for row in part)
        train.extend(row for part in values[cut:] for row in part)
    return train, validation


def pack(root, destination):
    root, destination = Path(root), Path(destination)
    rows = samples(root)
    if not rows:
        raise ValueError("Dataset is empty")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(destination), "x", zipfile.ZIP_DEFLATED) as archive:
        for path, _ in rows:
            archive.write(str(path), path.relative_to(root).as_posix())
    return destination


def unpack(content, parent):
    """Import just image files from class directories, with or without one wrapper."""
    if len(content) > MAX_UPLOAD:
        raise ValueError("ZIP exceeds 256 MiB")
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        files = [entry for entry in archive.infolist() if not entry.is_dir()]
        if len(files) > 50_000 or sum(entry.file_size for entry in files) > MAX_EXPANDED:
            raise ValueError("ZIP exceeds the extraction limit")
        images = []
        for entry in files:
            path = PurePosixPath(entry.filename)
            if (path.is_absolute() or ".." in path.parts or "\\" in entry.filename
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError("Unsafe ZIP member")
            if path.suffix.lower() in IMAGE_TYPES:
                if entry.file_size > MAX_IMAGE:
                    raise ValueError("An image in the ZIP exceeds 16 MiB")
                images.append((entry, path.parts))
        if not images:
            raise ValueError("No images in ZIP")
        wrapped = images[0][1][0] not in CLASSES
        wrapper = images[0][1][0]
        final = parent / ("dataset-" + uuid.uuid4().hex[:12])
        with tempfile.TemporaryDirectory(dir=str(parent)) as temporary:
            staged = Path(temporary) / "dataset"
            staged.mkdir()
            for entry, parts in images:
                remaining = parts[1:] if wrapped else parts
                if (wrapped and parts[0] != wrapper) or len(remaining) < 2 or remaining[0] not in CLASSES:
                    raise ValueError("Expected free/ and blocked/ image folders")
                dest = staged.joinpath(*remaining)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as source, dest.open("xb") as output:
                    shutil.copyfileobj(source, output)
            if {label for _, label in samples(staged)} != {0, 1}:
                raise ValueError("ZIP must contain photos of both classes")
            os.replace(str(staged), str(final))
    return final
