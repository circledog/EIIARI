import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from project6 import evaluate, train
from project6.yolo11n import inference, road


class Project6SmokeTests(unittest.TestCase):
    def test_dataset_and_augmentation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ('train', 'val'):
                images = root / 'images' / split
                labels = root / 'labels' / split
                images.mkdir(parents=True)
                labels.mkdir(parents=True)
                self.assertTrue(cv2.imwrite(str(images / 'sample.jpg'),
                                            np.zeros((64, 64, 3), dtype=np.uint8)))
                (labels / 'sample.txt').write_text('2 0.5 0.5 0.25 0.2\n')
            args = train.build_parser().parse_args(['--dataset', tmp, '--check-only'])
            images = train.validate_dataset(args.dataset)
            aug = root / 'aug'
            aug.mkdir()
            train.augment(root, images['train'], aug, {
                'rotation_degrees': 12, 'blur_lengths': [3], 'seed': 42,
                'motion_kernel': 'project4_line',
            })
            self.assertTrue((aug / 'images/00000000.jpg').is_file())
            cls, x, y, w, h = map(float, (aug / 'labels/00000000.txt').read_text().split())
            self.assertEqual(cls, 2)
            self.assertAlmostEqual(x, .5)
            self.assertAlmostEqual(y, .5)
            self.assertTrue(0 < w < 1 and 0 < h < 1)
            self.assertFalse((root / 'images/val/00000000.jpg').exists())
            (root / 'labels/val/sample.txt').unlink()
            with self.assertRaises(FileNotFoundError):
                train.validate_dataset(root)

    def test_evaluation_requires_ground_truth_but_no_training_split_or_weights(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / 'images/test'
            labels = root / 'labels/test'
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            (root / 'classes.txt').write_text('stop\npedestrian\nrail\nblocked\n')
            for stem in ('positive', 'background'):
                self.assertTrue(cv2.imwrite(str(images / (stem + '.jpg')),
                                            np.zeros((64, 64, 3), dtype=np.uint8)))
            (labels / 'positive.txt').write_text('0 .5 .5 .25 .25\n')
            args = evaluate.build_parser().parse_args(['--dataset', tmp, '--check-only'])
            with self.assertRaises(FileNotFoundError):
                evaluate.evaluate(args)
            (labels / 'background.txt').touch()
            self.assertEqual(evaluate.evaluate(args), {'images': 2, 'instances': 1})

    def test_evaluation_matches_controller_sign_priority_and_thresholds(self):
        def box(image_id, cls, width, height=20, score=0.9):
            return dict(image_id=image_id, category_id=cls, bbox=[0, 0, width, height], score=score)

        images = [dict(id=i, file_name=f'{i}.jpg', width=832) for i in range(1, 5)]
        annotations = [
            box(1, 0, 200), box(1, 3, 105),
            box(2, 0, 140, 80), box(2, 1, 150), box(2, 3, 100),
            box(3, 2, 20, 101),
        ]
        predictions = [
            box(1, 3, 105),
            box(2, 1, 150), box(2, 3, 110, score=0.2),
            box(3, 2, 20, 100), box(4, 3, 101),
        ]
        result = evaluate.score_sign_decisions(
            dict(images=images, annotations=annotations), predictions, 0.25)
        self.assertEqual([(row['expected'], row['predicted']) for row in result['images']],
                         [('blocked', 'blocked'), ('pedestrian', 'pedestrian'),
                          ('rail', 'none'), ('none', 'blocked')])
        self.assertEqual(result['accuracy'], 0.5)
        self.assertAlmostEqual(result['recall'], 2 / 3)
        self.assertEqual(result['classes']['stop'], dict(expected=0, tp=0, fn=0, recall=None))
        self.assertEqual(result['classes']['rail'], dict(expected=1, tp=0, fn=1, recall=0.0))
        self.assertEqual(result['blocked_correct'], 1)
        self.assertEqual(result['blocked_false_positives'], 1)

    def test_evaluation_distinguishes_no_detection_from_rejected_detections(self):
        images = [dict(id=i, file_name=f'{i}.jpg', width=416) for i in range(1, 4)]
        predictions = [
            dict(image_id=1, category_id=1, bbox=[0, 0, 20, 50], score=.9),
            dict(image_id=2, category_id=1, bbox=[0, 0, 20, 80], score=.2),
        ]
        report = evaluate.score_sign_decisions(dict(images=images, annotations=[]), predictions, .3)
        small, low_confidence, absent = report['images']
        self.assertEqual([row['predicted'] for row in report['images']], ['none'] * 3)
        self.assertEqual(small['detected_signs'], ['pedestrian'])
        self.assertTrue(low_confidence['below_confidence'])
        self.assertEqual(absent['detected_signs'], [])
        self.assertFalse(absent['below_confidence'])
        self.assertEqual(report['accuracy'], 1.0)

    def test_inference_uses_shared_sign_control(self):
        class Detector:
            def detect(self, frame, confidence):
                return np.array([[30, 40, 100, 110]]), np.array([.9]), [3]

        processor = inference.FrameProcessor(Detector(), .3, 'gray')
        frame = np.zeros((416, 416, 3), dtype=np.uint8)
        results = processor.inspect(frame)
        self.assertEqual(processor.render(frame, results).shape, frame.shape)
        settings = dict(inference.TUNING_DEFAULTS, sign_size_threshold=70)
        _, _, status = processor.motors(416, results, 'dual', settings)
        self.assertNotEqual(status, 'blocked')
        self.assertEqual(processor.sign_status(416, results, settings, status), '道路封閉（未過尺寸門檻）')
        self.assertEqual(processor.sign_status(416, ([], [], [], []), settings, status), '未偵測')
        settings['sign_size_threshold'] = 69
        self.assertEqual(processor.motors(416, results, 'dual', settings),
                         (0, 0, 'blocked'))
        parsed = inference.build_parser().parse_args(
            ['--environment', 'local', '--model', 'best.pt', '--image', 'sample.jpg'])
        self.assertFalse(parsed.drive)

    def test_stop_and_rail_tracks_reconnect_after_short_miss(self):
        box = [0, 0, 80, 80]
        nearby = [4, 3, 84, 83]
        for cls, label, duration in ((0, 'stop', 2), (1, 'rail', 5)):
            with self.subTest(sign=label):
                state = road.reset_actions()

                def step(now, boxes, classes):
                    return road.apply_signs(.4, .5, boxes, classes, 416, now, state)

                self.assertEqual(step(0, [box], [cls]), (0, 0, label))
                for frame in range(1, 2 * duration):
                    self.assertEqual(step(frame / 2, [nearby], [cls]), (0, 0, label))
                self.assertEqual(step(duration, [], []), (.4, .5, 'follow'))
                self.assertEqual(step(duration + .25, [nearby], [cls]), (.4, .5, 'follow'))
                self.assertIn('已觸發', road.sign_status([nearby], [cls], 416, 50, 'follow'))
                self.assertEqual(step(duration + 1.5, [nearby], [cls]), (0, 0, label))

    def test_sign_size_mode_switch_preserves_tracks(self):
        state = road.reset_actions()
        rail = [0, 0, 31, 100]
        self.assertIsNone(road.nearest_sign([rail], [1], 416, size_mode='width', rail_threshold=31))
        self.assertEqual(road.nearest_sign([rail], [1], 416, size_mode='width'), 1)
        self.assertEqual(road.apply_signs(.4, .5, [rail], [1], 416, 0, state,
                                          size_mode='width'), (0, 0, 'rail'))
        for now in range(1, 5):
            road.apply_signs(.4, .5, [rail], [1], 416, now, state)
        self.assertEqual(road.apply_signs(.4, .5, [rail], [1], 416, 5, state),
                         (.4, .5, 'follow'))
        signs = [rail, [100, 0, 160, 61]]
        self.assertEqual(road.nearest_sign(signs, [1, 0], 416), 1)
        self.assertEqual(road.nearest_sign(signs, [1, 0], 416, size_mode='width'), 0)

    def test_tracking_settings_change_live(self):
        box, shifted = [0, 0, 80, 80], [35, 0, 115, 80]
        for iou, gap, expected in ((.30, 3.0, 'follow'), (.50, 3.0, 'stop'),
                                   (.30, 1.0, 'stop')):
            with self.subTest(iou=iou, gap=gap):
                state = road.reset_actions()
                self.assertEqual(road.apply_signs(.4, .5, [box], [0], 416, 0, state),
                                 (0, 0, 'stop'))
                result = road.apply_signs(.4, .5, [shifted], [0], 416, 2.5, state,
                                          track_iou=iou, track_max_gap=gap)
                self.assertEqual(result[2], expected)

    def test_two_stop_signs_get_separate_triggers(self):
        first, second = [0, 0, 85, 85], [100, 0, 170, 70]
        state = road.reset_actions()
        self.assertEqual(road.apply_signs(.4, .5, [first, second], [0, 0], 416, 0, state),
                         (0, 0, 'stop'))
        for now in (.5, 1, 1.5):
            road.apply_signs(.4, .5, [second, first], [0, 0], 416, now, state)
        self.assertEqual(road.apply_signs(.4, .5, [second, first], [0, 0], 416, 2, state),
                         (0, 0, 'stop'))
        for now in (2.5, 3, 3.5, 4):
            result = road.apply_signs(.4, .5, [first, second], [0, 0], 416, now, state)
        self.assertEqual(result, (.4, .5, 'follow'))

    def test_tracks_before_size_threshold_and_closure_interrupts_stop(self):
        state = road.reset_actions()
        self.assertEqual(road.apply_signs(.4, .5, [[0, 0, 45, 45]], [0], 416, 0, state),
                         (.4, .5, 'follow'))
        self.assertEqual(road.apply_signs(.4, .5, [[0, 0, 60, 60]], [0], 416, .5, state),
                         (0, 0, 'stop'))
        self.assertEqual(state['tracker'].next_id, 2)
        self.assertEqual(road.apply_signs(.4, .5, [[0, 0, 60, 60]], [3], 416, 1, state),
                         (0, 0, 'blocked'))

    def test_notebook_code_parses(self):
        root = Path(train.__file__).parent
        for path in (root / 'YOLO11n_Colab_Training_project6.ipynb',
                     root / 'YOLO_Evaluation.ipynb', root / 'JetBot_Data_Collection.ipynb',
                     root / 'yolo11n/project6.ipynb'):
            with self.subTest(notebook=path):
                for cell in json.loads(path.read_text())['cells']:
                    if cell['cell_type'] == 'code':
                        ast.parse(''.join(cell['source']),
                                  feature_version=(3, 6) if path.parent.name == 'yolo11n'
                                  or path.name == 'JetBot_Data_Collection.ipynb' else None)


if __name__ == '__main__':
    unittest.main()
