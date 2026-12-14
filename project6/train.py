"""Validate an extracted dataset, train YOLOv4, YOLOv8 or YOLO11, and export Nano-compatible ONNX."""

import argparse
import json
import math
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

if __package__:
    from .yolo11n.yolo.yolo_to_onnx import export_onnx
else:
    from yolo11n.yolo.yolo_to_onnx import export_onnx

CLASS_NAMES = Path(__file__).with_name('classes.txt').read_text(encoding='utf-8').split()
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def validate_dataset(root, splits=('train', 'val'), class_names=CLASS_NAMES):
    root = Path(root)
    split_images = {}
    classes_file = root / 'classes.txt'
    if classes_file.is_file():
        names = [s.strip() for s in classes_file.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        if names != list(class_names):
            raise ValueError('classes.txt 與教材類別順序不同，請先確認標註 ID。')
    for split in splits:
        image_dir = root / 'images' / split
        label_dir = root / 'labels' / split
        images = sorted(p for p in image_dir.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images or not label_dir.is_dir():
            raise ValueError('缺少 ' + split + ' 的影像或標註資料夾。')
        for image_path in images:
            if cv2.imread(str(image_path), cv2.IMREAD_COLOR) is None:
                raise ValueError('無法讀取圖片：' + str(image_path))
            label_path = (label_dir / image_path.relative_to(image_dir)).with_suffix('.txt')
            if not label_path.is_file():
                raise FileNotFoundError('缺少標註：' + str(label_path))
            for line in label_path.read_text(encoding='utf-8-sig').splitlines():
                if not line.strip():
                    continue
                values = list(map(float, line.split()))
                if len(values) != 5 or not all(math.isfinite(v) for v in values):
                    raise ValueError('標註需為五欄有限數值：' + str(label_path))
                cls, x, y, w, h = values
                if not (cls.is_integer() and 0 <= cls < len(class_names) and 0 <= x <= 1 and 0 <= y <= 1
                        and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError('標註類別或座標不正確：' + str(label_path))
        split_images[split] = images
        print(split, len(images), '張圖片')

    return split_images


def rotate_labels(label_path, matrix, width, height):
    rows = []
    for line in label_path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        # Clip the source box before projecting its four corners.
        x1, x2 = max(0, x-w/2)*width, min(1, x+w/2)*width
        y1, y2 = max(0, y-h/2)*height, min(1, y+h/2)*height
        corners = np.array([[[x1, y1], [x1, y2], [x2, y1], [x2, y2]]])
        corners = cv2.transform(corners, matrix)[0]
        lo = np.clip(corners.min(axis=0), 0, (width, height))
        hi = np.clip(corners.max(axis=0), 0, (width, height))
        cx, cy = (lo + hi) / (2 * np.array([width, height]))
        bw, bh = (hi - lo) / np.array([width, height])
        if bw <= 0 or bh <= 0:
            continue
        rows.append(f'{int(cls)} {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}\n')
    return ''.join(rows)


def project4_motion_kernel(length, direction):
    """Centered line kernel adapted from project4/augmentation.py."""
    kernel = np.zeros((length, length), dtype=np.float32)
    center = (length - 1) / 2.0
    angle = math.radians(direction)
    dx, dy = center * math.cos(angle), center * math.sin(angle)
    start = (round((center - dx) * 16), round((center - dy) * 16))
    end = (round((center + dx) * 16), round((center + dy) * 16))
    cv2.line(kernel, start, end, 1.0, 1, cv2.LINE_AA, 4)
    return kernel / kernel.sum()


def rotated_line_kernel(length, direction):
    # Rotate a centered line over 180°; opposite directions share the same kernel.
    kernel = np.zeros((length, length), dtype=np.float32)
    center = (length - 1) / 2
    kernel[int(center), :] = 1.0
    rotation = cv2.getRotationMatrix2D((center, center), direction, 1.0)
    kernel = cv2.warpAffine(kernel, rotation, (length, length))
    return kernel / kernel.sum()


def augment(root, images, aug_root, settings):
    rotation_degrees = settings['rotation_degrees']
    blur_lengths = settings['blur_lengths']
    if not 0 <= rotation_degrees <= 45:
        raise ValueError('Rotation must be between 0 and 45 degrees.')
    if not blur_lengths or any(k % 2 == 0 or not 3 <= k <= 31 for k in blur_lengths):
        raise ValueError('Blur lengths must be odd integers from 3 through 31.')
    kernel_builder, border_mode = {
        'project4_line': (project4_motion_kernel, cv2.BORDER_REFLECT),
        'rotated_line': (rotated_line_kernel, cv2.BORDER_DEFAULT),
    }[settings['motion_kernel']]
    rng = random.Random(settings['seed'])
    (aug_root / 'images').mkdir()
    (aug_root / 'labels').mkdir()
    for index, original in enumerate(images):
        image = cv2.imread(str(original), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('無法讀取訓練圖片：' + str(original))
        height, width = image.shape[:2]
        angle = rng.uniform(-rotation_degrees, rotation_degrees)
        radians = math.radians(angle)
        c, s = abs(math.cos(radians)), abs(math.sin(radians))
        # Keep the entire rotated image in frame so edge objects stay labeled.
        scale = min(width / (width*c + height*s), height / (width*s + height*c))
        matrix = cv2.getRotationMatrix2D((width/2, height/2), angle, scale)
        rotated = cv2.warpAffine(image, matrix, (width, height), borderValue=(114, 114, 114))
        kernel = kernel_builder(rng.choice(blur_lengths), rng.uniform(0, 180))
        blurred = cv2.filter2D(rotated, -1, kernel, borderType=border_mode)
        source_label = (root / 'labels/train' /
                        original.relative_to(root / 'images/train')).with_suffix('.txt')
        out_image = aug_root / 'images' / f'{index:08d}.jpg'
        out_label = aug_root / 'labels' / f'{index:08d}.txt'
        if not cv2.imwrite(str(out_image), blurred):
            raise OSError('無法儲存增強圖片：' + str(out_image))
        out_label.write_text(rotate_labels(source_label, matrix, width, height), encoding='utf-8')


def train(args, class_names=CLASS_NAMES):
    class_names = list(class_names)
    dataset = Path(args.dataset).expanduser().resolve()
    if min(args.epochs, args.batch) < 1 or args.workers < 0:
        raise ValueError('Epochs and batch must be positive; workers must be nonnegative.')
    images = validate_dataset(dataset, class_names=class_names)
    if Path(args.name).name != args.name or args.name in ('', '.', '..'):
        raise ValueError('Run name must be a single directory name.')
    output = Path(args.output).expanduser().resolve()
    run = output / args.name
    last = run / 'weights/last.pt'
    settings_file = run / 'augmentation.json'
    settings = {
        'enabled': not args.no_augment, 'rotation_degrees': args.rotation,
        'blur_lengths': list(args.blur_lengths), 'seed': args.seed,
        'motion_kernel': 'project4_line',
    }
    if args.model == 'v4':
        return train_v4(args, dataset, images, run, settings, class_names)
    if args.darknet:
        raise ValueError('--darknet 僅用於 YOLOv4。')
    import torch
    import ultralytics
    from ultralytics import YOLO

    if args.resume:
        if not last.is_file():
            raise FileNotFoundError(last)
        if settings_file.is_file():
            saved = json.loads(settings_file.read_text(encoding='utf-8'))
            saved.setdefault('motion_kernel', 'rotated_line')
            settings['motion_kernel'] = saved['motion_kernel']
            if saved != settings:
                raise ValueError('Use the augmentation settings in {}'.format(settings_file))
        elif settings['enabled']:
            raise ValueError('Older run lacks augmentation settings. Use --no-augment.')
    elif run.exists():
        raise FileExistsError('Run already exists: {}'.format(run))

    # Keep the YAML at a stable path and its generated images alive during training.
    config_file = run / 'data.yaml'
    with TemporaryDirectory(prefix='project6-aug-') as temporary:
        train_paths = [str(dataset / 'images/train')]
        if settings['enabled']:
            aug_root = Path(temporary)
            augment(dataset, images['train'], aug_root, settings)
            train_paths.append(str(aug_root / 'images'))
        config = {
            'path': str(dataset), 'train': train_paths if settings['enabled'] else train_paths[0],
            'val': str(dataset / 'images/val'), 'names': dict(enumerate(class_names)),
        }
        if not args.resume:
            run.mkdir(parents=True, exist_ok=False)
            settings_file.write_text(json.dumps(settings, indent=2), encoding='utf-8')
        config_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        if args.resume:
            model = YOLO(str(last))
            if [model.names[i] for i in range(len(model.names))] != class_names:
                raise ValueError('Checkpoint class order differs from classes.txt.')
            # Ultralytics prefers the previous data path when that file still exists.
            # Redirect the checkpoint metadata to the YAML prepared for this session.
            model.ckpt['train_args']['data'] = str(config_file)
            model.train(resume=True, data=str(config_file), device=args.device)
        else:
            model = YOLO(args.weights or {'v8': 'yolov8n.pt', 'v11': 'yolo11n.pt'}[args.model])
            model.train(data=str(config_file), epochs=args.epochs, imgsz=320,
                        batch=args.batch, device=args.device, workers=args.workers,
                        project=str(output), name=args.name, exist_ok=True,
                        save=True, degrees=0.0, seed=args.seed)
        run = Path(model.trainer.save_dir)

    versions = {'python': sys.version.split()[0], 'torch': torch.__version__,
                'ultralytics': ultralytics.__version__, 'opencv': cv2.__version__}
    (run / 'package_versions.json').write_text(json.dumps(versions, indent=2), encoding='utf-8')
    best = run / 'weights/best.pt'
    if args.export:
        export_onnx(best, class_names=class_names)
    return best


def train_v4(args, dataset, images, run, settings, class_names=CLASS_NAMES):
    # The Project 5 helper is a sibling package for both CLI and notebooks.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        from project5.train import train_darknet
    finally:
        sys.path.pop(0)

    if args.resume or args.export:
        raise ValueError('YOLOv4 輸出 Darknet 權重，請取消接續訓練及 ONNX 匯出。')
    if args.max_batches < 10:
        raise ValueError('--max-batches 至少為 10。')
    if not args.darknet or not args.weights:
        raise ValueError('YOLOv4 需要 --darknet 和 --weights。')
    args.darknet = args.darknet.expanduser().resolve()
    args.weights = Path(args.weights).expanduser().resolve()
    template = args.darknet.parent / 'cfg/yolov4-custom.cfg'
    for path in (args.darknet, args.weights, template):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.imgsz = 320
    run.mkdir(parents=True, exist_ok=False)
    prepared = run / 'prepared'
    for split, paths in images.items():
        image_dir = prepared / 'images' / split
        label_dir = prepared / 'labels' / split
        image_dir.mkdir(parents=True, exist_ok=False)
        label_dir.mkdir(parents=True)
        for index, source in enumerate(paths):
            relative = source.relative_to(dataset / 'images' / split)
            stem = 'source_{:08d}'.format(index)
            staged = image_dir / (stem + '.jpg')
            if source.suffix.lower() in ('.jpg', '.jpeg'):
                staged.symlink_to(source)
            elif not cv2.imwrite(str(staged), cv2.imread(str(source))):
                raise OSError('無法轉換 Darknet 圖片：' + str(source))
            (label_dir / (stem + '.txt')).symlink_to(
                (dataset / 'labels' / split / relative).with_suffix('.txt'))
    if settings['enabled']:
        augmented = prepared / 'augmented'
        augmented.mkdir()
        augment(dataset, images['train'], augmented, settings)
        for folder in ('images', 'labels'):
            for path in (augmented / folder).iterdir():
                path.rename(prepared / folder / 'train' / path.name)
    (run / 'augmentation.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    train_darknet(args, prepared, run, class_names, include_test=False, existing_run=True)
    best = run / 'weights/yolov4_best.weights'
    if best.is_file():
        return best
    final = run / 'weights/yolov4_final.weights'
    if not final.is_file():
        raise FileNotFoundError(final)
    return final


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, help='Extracted YOLO dataset folder')
    parser.add_argument('--output', default='runs/project6', help='Parent directory for run outputs')
    parser.add_argument('--name', default='road11_aug')
    parser.add_argument('--model', choices=('v4', 'v8', 'v11'), default='v11')
    parser.add_argument('--weights', help='Starting .pt or (v4) Darknet .weights')
    parser.add_argument('--darknet', type=Path, help='AlexeyAB Darknet binary for v4')
    parser.add_argument('--max-batches', type=int, default=8000, help='Darknet v4 iterations')
    parser.add_argument('--subdivisions', type=int, choices=(8, 16, 32, 64), default=16)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='0', help='GPU index or cpu')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--no-augment', action='store_true')
    parser.add_argument('--rotation', type=float, default=12)
    parser.add_argument('--blur-lengths', type=int, nargs='+', default=[3, 5, 7, 9])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--export', action='store_true', help='Export best.pt to ONNX after training')
    parser.add_argument('--check-only', action='store_true', help='Validate files without loading YOLO')
    return parser


def main():
    args = build_parser().parse_args()
    if args.check_only:
        validate_dataset(Path(args.dataset).expanduser())
    else:
        print('Best weights:', train(args))


if __name__ == '__main__':
    main()
