"""Train YOLOv4 (Darknet), YOLOv8 or YOLO11 on one prepared dataset."""
import argparse
import re
import shlex
import subprocess
from pathlib import Path

import yaml


def darknet_config(template, classes, size, batches, subdivisions):
    parts = re.split(r"(?m)^\[([^]]+)\][ \t]*$", template)
    heads = 0

    def setting(body, key, value):
        pattern = r"(?m)^[ \t]*" + re.escape(key) + r"[ \t]*=[^\r\n]*"
        body, count = re.subn(pattern, "{}={}".format(key, value), body)
        return body if count else body.rstrip() + "\n{}={}\n\n".format(key, value)

    for i in range(1, len(parts), 2):
        section = parts[i]
        if section == "net":
            for key, value in {
                "width": size, "height": size, "batch": 64, "subdivisions": subdivisions,
                "max_batches": batches, "steps": "{},{}".format(int(.8*batches), int(.9*batches)),
                "mosaic": 0, "flip": 0, "angle": 0, "saturation": 1, "exposure": 1,
                "hue": 0, "blur": 0, "mixup": 0,
            }.items():
                parts[i+1] = setting(parts[i+1], key, value)
        elif section == "yolo":
            mask = re.search(r"(?m)^\s*mask\s*=\s*([\d, \t]+)", parts[i+1])
            if not mask or i < 3 or parts[i-2] != "convolutional":
                raise ValueError("無法辨識 YOLO head 與其上一層卷積")
            parts[i-1] = setting(parts[i-1], "filters", (classes + 5) * len(mask[1].split(",")))
            for key, value in {"classes": classes, "jitter": 0, "random": 0}.items():
                parts[i+1] = setting(parts[i+1], key, value)
            heads += 1
    if heads not in (2, 3):
        raise ValueError("預期 YOLOv4-tiny 的 2 個或 YOLOv4 的 3 個 heads")
    return parts[0] + "".join("[{}]{}".format(parts[i], parts[i+1])
                              for i in range(1, len(parts), 2))


def train_darknet(args, dataset, run, names, include_test=True, existing_run=False):
    if not all((args.darknet, args.weights)):
        raise ValueError("YOLOv4 需要 --darknet 和 --weights")
    binary = args.darknet.resolve()
    weights = args.weights.resolve()
    variant = "yolov4-tiny" if args.model == "v4-tiny" else "yolov4"
    template = binary.parent / "cfg" / (variant + "-custom.cfg")
    for path in (binary, weights, template):
        if not path.is_file():
            raise FileNotFoundError(path)
    cfg = run / (variant + ".cfg")
    cfg_text = darknet_config(template.read_text(), len(names), args.imgsz,
                              args.max_batches or max(2000 * len(names), 2000), args.subdivisions)
    run.mkdir(parents=True, exist_ok=existing_run)
    backup = run / "weights"
    backup.mkdir()
    cfg.write_text(cfg_text)
    names_path = run / "obj.names"
    names_path.write_text("\n".join(names) + "\n", encoding="utf-8")
    # AlexeyAB Darknet maps /JPEGImages/ to /labels/ when resolving annotations.
    (run / "JPEGImages").symlink_to(dataset / "images", target_is_directory=True)
    (run / "labels").symlink_to(dataset / "labels", target_is_directory=True)
    splits = ("train", "val", "test") if include_test else ("train", "val")
    for split in splits:
        images = sorted(p for p in (run / "JPEGImages" / split).iterdir() if p.is_file())
        if not images:
            raise ValueError("空的切分：" + split)
        (run / (split + ".txt")).write_text("\n".join(map(str, images)) + "\n")
    data_files = [("obj.data", "val")]
    if include_test:
        data_files.append(("test.data", "test"))
    for filename, split in data_files:
        (run / filename).write_text(
            "classes={}\ntrain={}\nvalid={}\nnames={}\nbackup={}\n".format(
                len(names), run/"train.txt", run/(split+".txt"), names_path, backup))
    command = [str(binary), "detector", "train", str(run / "obj.data"), str(cfg),
               str(weights), "-map", "-dont_show"]
    command += ["-nogpu"] if args.device == "cpu" else ["-gpus", args.device]
    print(shlex.join(command), flush=True)
    subprocess.run(command, cwd=run, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("v4", "v4-tiny", "v8", "v11"), required=True)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--darknet", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--subdivisions", type=int, choices=(8, 16, 32, 64), default=16)
    parser.add_argument("--max-batches", type=int)
    args = parser.parse_args()
    if (args.imgsz < 32 or args.imgsz % 32 or min(args.epochs, args.batch) < 1
            or (args.max_batches is not None and args.max_batches < 10)):
        parser.error("imgsz 須為 32 的正倍數，epochs/batch 須為正，max-batches 至少 10")
    dataset, run = args.dataset.resolve(), args.run.resolve()
    data_path = dataset / "data.yaml"
    names = yaml.safe_load(data_path.read_text(encoding="utf-8"))["names"]
    if run.exists():
        raise FileExistsError(run)
    if args.model.startswith("v4"):
        train_darknet(args, dataset, run, [names[i] for i in range(len(names))])
    else:
        from ultralytics import YOLO

        model = YOLO(str(args.weights) if args.weights else
                     {"v8": "yolov8n.pt", "v11": "yolo11n.pt"}[args.model])
        model.train(data=str(data_path), project=str(run.parent), name=run.name,
                    device=args.device, imgsz=args.imgsz, epochs=args.epochs,
                    batch=args.batch, seed=args.seed, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
                    translate=0.0, scale=0.0, fliplr=0.0, mosaic=0.0,
                    mixup=0.0, copy_paste=0.0)


if __name__ == "__main__":
    main()
