"""Validate manually split LabelImg exports and package them for Colab."""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import zipfile

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CLASSES = ("stop", "pedestrian", "rail", "blocked")


def read_labels(path):
    counts = Counter()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cls, x, y, width, height = map(float, line.split())
            if not all(math.isfinite(value) for value in (cls, x, y, width, height)):
                raise ValueError
            if not (cls.is_integer() and 0 <= cls < len(CLASSES)
                    and 0 <= x <= 1 and 0 <= y <= 1
                    and 0 < width <= 1 and 0 < height <= 1):
                raise ValueError
        except ValueError:
            raise ValueError("{}:{} 應為有效的 YOLO 類別與正規化座標".format(path, number))
        counts[int(cls)] += 1
    return counts


def collect(folder, split, seen):
    if not folder.is_dir():
        raise ValueError("找不到資料夾 {}".format(folder))
    images = sorted(path for path in folder.iterdir()
                    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError("{} 沒有圖片".format(folder))
    classes_file = folder / "classes.txt"
    if classes_file.is_file():
        names = classes_file.read_text(encoding="utf-8-sig").splitlines()
        if tuple(name.strip() for name in names if name.strip()) != CLASSES:
            raise ValueError("{} 類別順序應為 {}".format(classes_file, ", ".join(CLASSES)))
    pairs = []
    labels = set()
    counts = Counter()
    for image in images:
        label = image.with_suffix(".txt")
        if label in labels:
            raise ValueError("{} 有多張同主檔名圖片".format(label))
        if not label.is_file():
            raise ValueError("缺少標註 {}".format(label))
        labels.add(label)
        counts.update(read_labels(label))
        digest = hashlib.sha256(image.read_bytes()).digest()
        previous = seen.get(digest)
        if previous and previous[0] != split:
            raise ValueError("train 與 val 有相同圖片：{}、{}".format(previous[1], image))
        seen[digest] = split, image
        pairs.append((image, label))
    for path in folder.glob("*.txt"):
        if path != classes_file and path not in labels:
            raise ValueError("標註找不到對應圖片 {}".format(path))
    missing = [name for cls, name in enumerate(CLASSES) if not counts[cls]]
    if missing:
        raise ValueError("{} 缺少類別 {}".format(split, ", ".join(missing)))
    return pairs, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("road_signs.zip"))
    args = parser.parse_args()
    seen = {}
    try:
        splits = {split: collect(folder, split, seen)
                  for split, folder in (("train", args.train), ("val", args.val))}
        with args.output.open("xb") as destination:
            try:
                with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr("road_signs/classes.txt", "\n".join(CLASSES) + "\n")
                    for split, (pairs, _) in splits.items():
                        for image, label in pairs:
                            archive.write(image, "road_signs/images/{}/{}".format(split, image.name))
                            archive.write(label, "road_signs/labels/{}/{}".format(split, label.name))
            except BaseException:
                destination.close()
                args.output.unlink()
                raise
    except (OSError, ValueError) as exc:
        parser.exit(1, "資料打包失敗：{}\n".format(exc))
    for split, (pairs, counts) in splits.items():
        print("{}: {} 張；{}".format(split, len(pairs),
              ", ".join("{}={}".format(name, counts[cls]) for cls, name in enumerate(CLASSES))))
    print("已建立 {}".format(args.output))


if __name__ == "__main__":
    main()
