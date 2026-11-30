"""Validate YOLO labels and build a shared train/val/test dataset."""
import argparse
import hashlib
import math
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml


SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def read_labels(path, class_count):
    boxes = []
    for row, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cls, *coords = line.split()
            index = int(cls)
            x, y, w, h = map(float, coords)
            edges = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            if (not 0 <= index < class_count or not all(map(math.isfinite, edges))
                    or min(w, h) <= 0 or min(edges) < -1e-6 or max(edges) > 1 + 1e-6):
                raise ValueError
        except ValueError as exc:
            raise ValueError("{}:{} 無效的 YOLO 方框".format(path, row)) from exc
        boxes.append((index, *edges))
    return boxes


def augment(image, boxes, rng):
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2),
                                    rng.uniform(-10, 10), rng.uniform(0.95, 1.05))
    matrix[:, 2] += rng.uniform(-0.03, 0.03, 2) * [width, height]
    warped_boxes = []
    for cls, left, top, right, bottom in boxes:
        corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
        points = cv2.transform((corners * [width, height])[None], matrix)[0] / [width, height]
        if points.min() < 0 or points.max() > 1:
            # Keep every annotated instance when a transform would crop a box.
            warped_boxes = boxes
            break
        warped_boxes.append((cls, *points.min(0), *points.max(0)))
    else:
        image = cv2.warpAffine(image, matrix, (width, height), borderValue=(114, 114, 114))
    if rng.random() < 0.5:
        image = cv2.flip(image, 1)
        warped_boxes = [(cls, 1-r, t, 1-l, b) for cls, l, t, r, b in warped_boxes]
    image = np.clip(image.astype(np.float32) * rng.uniform(0.85, 1.15)
                    + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
    length = int(rng.choice([3, 5, 7, 9]))
    angle = rng.uniform(0, math.pi)
    radius = (length - 1) / 2
    dx, dy = round(radius * math.cos(angle)), round(radius * math.sin(angle))
    center = length // 2
    kernel = np.zeros((length, length), dtype=np.float32)
    cv2.line(kernel, (center-dx, center-dy), (center+dx, center+dy), 1.0, 1)
    return cv2.filter2D(image, -1, kernel / kernel.sum()), warped_boxes


def write_labels(path, boxes):
    rows = ["{} {:.8f} {:.8f} {:.8f} {:.8f}\n".format(
        cls, (l+r)/2, (t+b)/2, r-l, b-t) for cls, l, t, r, b in boxes]
    path.write_text("".join(rows), encoding="utf-8")


def split_paths(source, split):
    # Standalone YOLO and Roboflow YOLO exports.
    for alias in (("val", "valid") if split == "val" else (split,)):
        for images, labels in ((source/"images"/alias, source/"labels"/alias),
                               (source/alias/"images", source/alias/"labels")):
            if images.is_dir() and labels.is_dir():
                return images, labels
    raise ValueError("找不到 {} 的 images 和 labels 資料夾".format(split))


def prepare(source, output, classes, copies, seed):
    rng = np.random.default_rng(seed)
    seen = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        for split in SPLITS:
            images, labels = split_paths(source, split)
            files = sorted(p for p in images.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
            if not files:
                raise ValueError("{} 沒有圖片".format(split))
            expected = {p.relative_to(images).with_suffix(".txt") for p in files}
            actual = {p.relative_to(labels) for p in labels.rglob("*.txt")
                      if p.name != "classes.txt"}
            if len(expected) != len(files) or expected != actual:
                raise ValueError("{} 標註配對錯誤：缺少 {}，多出 {}，或同名影像".format(
                    split, sorted(expected-actual)[:5], sorted(actual-expected)[:5]))
            counts = np.zeros(len(classes), dtype=int)
            for index, path in enumerate(files):
                digest = hashlib.sha256(path.read_bytes()).digest()
                if digest in seen and seen[digest][0] != split:
                    raise ValueError("跨切分重複影像：{}、{}".format(seen[digest][1], path))
                seen[digest] = (split, path)
                boxes = read_labels(labels / path.relative_to(images).with_suffix(".txt"), len(classes))
                image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                if image is None:
                    raise ValueError("無法讀取 {}".format(path))
                for box in boxes:
                    counts[box[0]] += 1
                target_images = stage / "images" / split
                target_labels = stage / "labels" / split
                target_images.mkdir(parents=True, exist_ok=True)
                target_labels.mkdir(parents=True, exist_ok=True)
                stem = "{:07d}".format(index)
                shutil.copyfile(path, target_images / (stem + path.suffix.lower()))
                write_labels(target_labels / (stem + ".txt"), boxes)
                for copy in range(copies if split == "train" else 0):
                    augmented, new_boxes = augment(image, boxes, rng)
                    name = "{}_aug{}".format(stem, copy + 1)
                    if not cv2.imwrite(str(target_images / (name + ".jpg")), augmented):
                        raise OSError("無法寫入增強圖片 " + name)
                    write_labels(target_labels / (name + ".txt"), new_boxes)
            if split == "train" and not counts.all():
                raise ValueError("train 缺少類別：" + ", ".join(c for c, count in zip(classes, counts) if not count))
            print("{}: {} originals, boxes by class: {}".format(split, len(files), counts.tolist()))
        config = {"path": str(output), **{split: "images/" + split for split in SPLITS},
                  "names": dict(enumerate(classes))}
        (stage / "data.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", type=Path, default=Path(__file__).with_name("classes.txt"))
    parser.add_argument("--copies", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    classes = args.classes.read_text(encoding="utf-8-sig").splitlines()
    if (not classes or any(not c or c.strip() != c for c in classes)
            or len(set(classes)) != len(classes) or args.copies < 0 or args.seed < 0):
        parser.error("類別應逐行排列、不可重複或留空，copies 與 seed 須非負")
    data_yaml = args.source / "data.yaml"
    if data_yaml.is_file():
        names = yaml.safe_load(data_yaml.read_text(encoding="utf-8-sig")).get("names")
        if isinstance(names, dict):
            names = [names.get(i, names.get(str(i))) for i in range(len(names))]
        if names is not None and names != classes:
            parser.error("data.yaml 類別順序與 --classes 不一致")
    prepare(args.source.resolve(), args.output.resolve(), classes, args.copies, args.seed)


if __name__ == "__main__":
    main()
