"""Score a labeled Project 6 test split with a saved detector, without training."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import cv2
import numpy as np

if __package__:
    from .train import CLASS_NAMES, validate_dataset
    from .yolo11n import road
    from .yolo11n.utils.yolo_classes import CONTROL_CLASS_MAP
else:
    from train import CLASS_NAMES, validate_dataset
    from yolo11n import road
    from yolo11n.utils.yolo_classes import CONTROL_CLASS_MAP


def read_test(root):
    if not (root / 'classes.txt').is_file():
        raise ValueError('測試集需要 classes.txt，順序為 ' + ', '.join(CLASS_NAMES))
    images = validate_dataset(root, splits=('test',))['test']
    records = []
    annotations = []
    for image_id, path in enumerate(images, 1):
        height, width = cv2.imread(str(path)).shape[:2]
        relative = path.relative_to(root / 'images/test')
        records.append(dict(id=image_id, file_name=str(relative), width=width, height=height))
        label = (root / 'labels/test' / relative).with_suffix('.txt')
        for line in label.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            cls, x, y, w, h = map(float, line.split())
            x1, y1 = max(0, x - w / 2), max(0, y - h / 2)
            x2, y2 = min(1, x + w / 2), min(1, y + h / 2)
            bbox = [x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height]
            annotations.append(dict(id=len(annotations) + 1, image_id=image_id,
                                    category_id=int(cls), bbox=bbox, iscrowd=0,
                                    area=bbox[2] * bbox[3]))
    if not annotations:
        raise ValueError('測試集沒有任何正樣本框，無法計算 AP。')
    return images, dict(images=records, annotations=annotations,
                        categories=[dict(id=i, name=name) for i, name in enumerate(CLASS_NAMES)])


def load_detector(args):
    weights = Path(args.weights).expanduser().resolve()
    expected = '.weights' if args.model == 'v4' else '.pt'
    if weights.suffix.lower() != expected or not weights.is_file():
        raise ValueError('請提供現有的 ' + expected + ' 權重檔：' + str(weights))
    if args.model == 'v4':
        if not args.cfg or not Path(args.cfg).expanduser().is_file():
            raise ValueError('YOLOv4 需要與權重配對的 --cfg。')
        if args.device != 'cpu':
            raise ValueError('YOLOv4 OpenCV DNN 評分請用 --device cpu。')
        if not hasattr(cv2.dnn, 'readNetFromDarknet'):
            raise ValueError('YOLOv4 評分需要 OpenCV 4.x 的 Darknet DNN 載入器。')
        cfg = Path(args.cfg).expanduser()
        cfg_text = cfg.read_text()
        from configparser import ConfigParser
        # Darknet repeats layer sections. Only [net] supplies the input size.
        config = ConfigParser(inline_comment_prefixes=('#', ';'), strict=False)
        sections = re.split(r'(?m)^\s*\[([^]\r\n]+)\][ \t]*$', cfg_text)
        heads = [i for i in range(1, len(sections), 2) if sections[i] == 'yolo']
        if sections[1:2] != ['net'] or not heads:
            raise ValueError('需要含 [net] 與 [yolo] 的 Darknet cfg。')
        config.read_string('[net]' + sections[2])
        for index in heads:
            body = re.sub(r'(?m)^\s*(thresh|nms_threshold)\s*=.*$', '', sections[index+1])
            sections[index+1] = body.rstrip() + '\nthresh=0\nnms_threshold=0\n'
        cfg_text = sections[0] + ''.join('[{}]{}'.format(sections[i], sections[i+1])
                                         for i in range(1, len(sections), 2))
        size = args.imgsz or (config.getint('net', 'width'), config.getint('net', 'height'))
        size = (size, size) if isinstance(size, int) else size
        detector = cv2.dnn.readNetFromDarknet(np.frombuffer(cfg_text.encode(), dtype=np.uint8),
                                              np.fromfile(str(weights), dtype=np.uint8))
        layers = detector.getUnconnectedOutLayersNames()

        def predict(path):
            image = cv2.imread(str(path))
            h, w = image.shape[:2]
            detector.setInput(cv2.dnn.blobFromImage(image, 1 / 255, size, swapRB=True))
            groups = [[] for _ in CLASS_NAMES]
            for layer in detector.forward(layers):
                if layer.shape[-1] != 5 + len(CLASS_NAMES):
                    raise ValueError('YOLOv4 cfg 須包含四類，順序依 classes.txt。')
                for row in layer:
                    cls = int(np.argmax(row[5:]))
                    score = float(row[5 + cls])
                    if score < args.min_conf:
                        continue
                    x, y, bw, bh = map(float, row[:4])
                    groups[cls].append(([(x-bw/2)*w, (y-bh/2)*h, bw*w, bh*h], score))
            kept = []
            for cls, group in enumerate(groups):
                if group:
                    boxes, scores = zip(*group)
                    keep = cv2.dnn.NMSBoxes(boxes, scores, args.min_conf, args.iou)
                    for index in np.asarray(keep, dtype=int).reshape(-1):
                        x, y, bw, bh = boxes[index]
                        kept.append((cls, scores[index], (x, y, x+bw, y+bh)))
            yield from sorted(kept, key=lambda item: item[1], reverse=True)[:300]

        return predict

    from ultralytics import YOLO

    if args.cfg:
        raise ValueError('--cfg 僅用於 YOLOv4。')
    detector = YOLO(str(weights), task='detect')
    if [detector.names[i] for i in range(len(detector.names))] != CLASS_NAMES:
        raise ValueError('模型的類別名稱或 ID 順序與 Project 6 不符。')

    def predict(path):
        result = detector.predict(str(path), device=args.device, imgsz=args.imgsz or 320,
                                  conf=args.min_conf, iou=args.iou, max_det=300, verbose=False)[0]
        for x1, y1, x2, y2, score, cls in result.boxes.data.cpu().tolist():
            yield int(cls), score, (x1, y1, x2, y2)

    return predict


def score_predictions(dataset, predictions, confidence):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truth = COCO()
    truth.dataset = dataset
    truth.createIndex()
    if predictions:
        detected = truth.loadRes(predictions)
    else:
        detected = COCO()
        detected.dataset = dict(dataset, annotations=[])
        detected.createIndex()
    evaluator = COCOeval(truth, detected, 'bbox')
    evaluator.evaluate()
    evaluator.accumulate()
    by_class = {}
    overall = np.zeros(3, dtype=int)
    for cls, name in enumerate(CLASS_NAMES):
        entries = [e for e in evaluator.evalImgs
                   if e and e['category_id'] == cls and e['aRng'] == evaluator.params.areaRng[0]]
        tp = fp = total = 0
        for entry in entries:
            selected = (np.asarray(entry['dtScores']) >= confidence) & ~entry['dtIgnore'][0]
            matched = entry['dtMatches'][0] > 0
            tp += np.count_nonzero(selected & matched)
            fp += np.count_nonzero(selected & ~matched)
            total += np.count_nonzero(entry['gtIgnore'] == 0)
        overall += [tp, fp, total]
        ap = evaluator.eval['precision'][:, :, cls, 0, -1]
        by_class[name] = dict(instances=int(total), precision=float(tp / (tp + fp)) if tp + fp else 0.0,
                              recall=float(tp / total) if total else None,
                              ap50=float(ap[0][ap[0] >= 0].mean()) if total else None,
                              ap50_95=float(ap[ap >= 0].mean()) if total else None)
    tp, fp, total = overall
    return dict(images=len(dataset['images']), confidence=confidence, instances=int(total),
                precision=float(tp / (tp + fp)) if tp + fp else 0.0,
                recall=float(tp / total),
                map50=float(np.mean([m['ap50'] for m in by_class.values() if m['instances']])),
                map50_95=float(np.mean([m['ap50_95'] for m in by_class.values() if m['instances']])),
                classes=by_class)


def score_sign_decisions(dataset, predictions, confidence, threshold=road.SIGN_SIZE_THRESHOLD,
                         size_mode="longest", rail_threshold=road.RAIL_SIZE_THRESHOLD):
    """Compare the controller's selected sign on each independent test image."""
    truth_by_image = defaultdict(list)
    predictions_by_image = defaultdict(list)
    for annotation in dataset['annotations']:
        truth_by_image[annotation['image_id']].append(annotation)
    for detection in predictions:
        predictions_by_image[detection['image_id']].append(detection)

    labels = [*CLASS_NAMES, 'none']
    no_sign = len(CLASS_NAMES)
    matrix = [[0] * len(labels) for _ in labels]
    decisions = []

    def pick(detections, width):
        boxes, control_ids = [], []
        for detection in detections:
            x, y, w, h = detection['bbox']
            boxes.append((x, y, x + w, y + h))
            control_ids.append(CONTROL_CLASS_MAP[detection['category_id']])
        selected = road.nearest_sign(boxes, control_ids, width, threshold, size_mode, rail_threshold)
        return no_sign if selected is None else CONTROL_CLASS_MAP.index(selected)

    for image in dataset['images']:
        annotations = truth_by_image[image['id']]
        detections = predictions_by_image[image['id']]
        qualified = [d for d in detections if d['score'] >= confidence]
        expected = pick(annotations, image['width'])
        predicted = pick(qualified, image['width'])
        matrix[expected][predicted] += 1
        decisions.append(dict(image=image['file_name'], expected=labels[expected],
                              predicted=labels[predicted],
                              annotated_signs=sorted({CLASS_NAMES[d['category_id']] for d in annotations}),
                              detected_signs=sorted({CLASS_NAMES[d['category_id']] for d in qualified}),
                              below_confidence=bool(detections and not qualified)))
    correct = sum(row[i] for i, row in enumerate(matrix))
    by_class = {}
    for i, name in enumerate(CLASS_NAMES):
        expected = sum(matrix[i])
        tp = matrix[i][i]
        by_class[name] = dict(expected=expected, tp=tp, fn=expected - tp,
                              recall=tp / expected if expected else None)
    tp = sum(scores['tp'] for scores in by_class.values())
    expected = sum(scores['expected'] for scores in by_class.values())
    blocked = CLASS_NAMES.index('blocked')
    blocked_total = sum(matrix[blocked])
    return dict(labels=labels, matrix=matrix, correct=correct, total=len(decisions),
                accuracy=correct / len(decisions), recall=tp / expected if expected else None,
                classes=by_class, blocked_total=blocked_total,
                blocked_correct=matrix[blocked][blocked],
                blocked_false_positives=sum(row[blocked] for i, row in enumerate(matrix) if i != blocked),
                images=decisions)


def evaluate(args):
    if not 0 < args.min_conf <= args.conf <= 1 or not 0 < args.iou <= 1:
        raise ValueError('需滿足 0 < min-conf ≤ conf ≤ 1，且 0 < iou ≤ 1。')
    if not (1 <= args.sign_size_threshold <= 416 and 1 <= args.rail_size_threshold <= 416):
        raise ValueError('路牌尺寸門檻須介於 1 和 416。')
    if args.imgsz is not None and (args.imgsz < 32 or args.imgsz % 32):
        raise ValueError('imgsz 須為 32 的正倍數。')
    root = Path(args.dataset).expanduser().resolve()
    images, dataset = read_test(root)
    if args.check_only:
        return dict(images=len(images), instances=len(dataset['annotations']))
    if not args.weights:
        raise ValueError('評分需要 --weights。')
    predict = load_detector(args)
    predictions = []
    for record, image in zip(dataset['images'], images):
        for cls, score, (x1, y1, x2, y2) in predict(image):
            x1, x2 = np.clip([x1, x2], 0, record['width'])
            y1, y2 = np.clip([y1, y2], 0, record['height'])
            if x2 > x1 and y2 > y1:
                predictions.append(dict(image_id=record['id'], category_id=cls, score=score,
                                        bbox=list(map(float, (x1, y1, x2-x1, y2-y1)))))
    report = score_predictions(dataset, predictions, args.conf)
    report['sign_decisions'] = score_sign_decisions(dataset, predictions, args.conf, args.sign_size_threshold,
                                                     **road.sign_rule(vars(args)))
    report['sign_size_threshold'] = args.sign_size_threshold
    report['sign_size_mode'] = args.sign_size_mode
    report['rail_size_threshold'] = args.rail_size_threshold
    report.update(model=args.model, dataset=str(root), weights=str(Path(args.weights).expanduser().resolve()),
                  min_confidence=args.min_conf, nms_iou=args.iou)
    if args.output:
        output = Path(args.output).expanduser()
        if output.suffix != '.json' or root in output.resolve().parents:
            raise ValueError('報告須為測試資料夾外的 .json 檔。')
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--model', choices=('v4', 'v8', 'v11'), default='v11')
    parser.add_argument('--weights')
    parser.add_argument('--cfg', help='Matching Darknet cfg for YOLOv4')
    parser.add_argument('--device', default='cpu', help='Ultralytics device, e.g. 0 or cpu. v4 uses CPU.')
    parser.add_argument('--imgsz', type=int, help='Overrides 320 (v8/v11) or cfg dimensions (v4)')
    parser.add_argument('--conf', type=float, default=.25, help='Precision/recall score threshold')
    parser.add_argument('--sign-size-mode', choices=('longest', 'width'), default='longest')
    parser.add_argument('--rail-size-threshold', type=float, default=road.RAIL_SIZE_THRESHOLD)
    parser.add_argument('--sign-size-threshold', type=float, default=road.SIGN_SIZE_THRESHOLD,
                        help='Minimum sign size on the 416 px reference scale, exclusive')
    parser.add_argument('--min-conf', type=float, default=.001, help='Prediction score floor for AP')
    parser.add_argument('--iou', type=float, default=.45, help='NMS overlap threshold')
    parser.add_argument('--output', help='Optional new JSON report path')
    parser.add_argument('--check-only', action='store_true', help='Validate labels without loading a model')
    return parser


def main():
    parser = build_parser()
    try:
        print(json.dumps(evaluate(parser.parse_args()), indent=2, ensure_ascii=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
