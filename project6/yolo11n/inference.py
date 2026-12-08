"""Project 6 image inference and JetBot driving, shared by CLI and Jupyter."""

import argparse
from pathlib import Path
import threading
import time

import cv2

if __package__:
    from . import road
    from .control import CONTROL_HELP, DEFAULTS, SteeringController
    from .control_dual import DUAL_DEFAULTS, DualLookaheadController
    from .utils.drive_session import DriveSession
    from .utils.visualization import BBoxVisualization
    from .utils.yolo_classes import CLASSES_LIST, CONTROL_CLASS_MAP, TRACK_SETTINGS, SIGN_SIZE_MODES, get_cls_dict
else:
    import road
    from control import CONTROL_HELP, DEFAULTS, SteeringController
    from control_dual import DUAL_DEFAULTS, DualLookaheadController
    from utils.drive_session import DriveSession
    from utils.visualization import BBoxVisualization
    from utils.yolo_classes import CLASSES_LIST, CONTROL_CLASS_MAP, TRACK_SETTINGS, SIGN_SIZE_MODES, get_cls_dict


DEFAULT_ENGINE = Path(__file__).resolve().parent / 'yolo/best_nano.engine'
CONTROL_RANGES = {
    'sign_size_threshold': (1.0, 416.0, 1.0),
    'rail_size_threshold': (1.0, 416.0, 1.0),
    'max_speed': (0.0, 0.40, 0.01), 'min_speed': (0.0, 0.40, 0.01),
    'kp': (0.0, 1.0, 0.01), 'ki': (0.0, 0.5, 0.005), 'kd': (0.0, 0.1, 0.001),
    'bias': (-0.3, 0.3, 0.01), 'turn_slowdown': (0.0, 1.0, 0.05),
    'angle_alpha': (0.05, 1.0, 0.05), 'slew_per_second': (0.0, 3.0, 0.1),
    'max_output': (0.0, 0.40, 0.01), 'far_fraction': (0.50, 0.75, 0.01),
    'heading_weight': (0.0, 2.0, 0.05), 'filter_tau': (0.0, 0.50, 0.01),
}
CONTROL_RANGES.update({name: tuple(spec[1:4]) for name, spec in TRACK_SETTINGS.items()})
TUNING_DEFAULTS = dict(DEFAULTS, sign_size_threshold=road.SIGN_SIZE_THRESHOLD,
                       rail_size_threshold=road.RAIL_SIZE_THRESHOLD, **DUAL_DEFAULTS)
TUNING_DEFAULTS.update({name: spec[0] for name, spec in TRACK_SETTINGS.items()})


class LocalDetector:
    def __init__(self, model, device):
        from ultralytics import YOLO

        self.model = YOLO(str(model))
        self.device = device
        if [self.model.names[i] for i in range(len(self.model.names))] != CLASSES_LIST:
            raise ValueError('Model class order must match project6/classes.txt.')

    def detect(self, frame, confidence):
        result = self.model.predict(frame, imgsz=320, rect=False, conf=confidence,
                                    device=self.device, verbose=False)[0].boxes
        return (result.xyxy.cpu().numpy().round().astype(int),
                result.conf.cpu().numpy(),
                [CONTROL_CLASS_MAP[int(cls)] for cls in result.cls.cpu().tolist()])

    def close(self):
        self.model = None


def load_detector(environment, model, device=None):
    if environment == 'local':
        return LocalDetector(Path(model).expanduser(), device)
    if __package__:
        from .utils.yolo import TRT_YOLO
    else:
        from utils.yolo import TRT_YOLO
    return TRT_YOLO(str(Path(model).expanduser()), (320, 320),
                    class_map=CONTROL_CLASS_MAP, device=int(device or 0))


def open_camera(kind, device, width, height):
    if kind == 'csi':
        from jetbot import Camera

        camera = Camera.instance(width=width, height=height)
        camera.start()
        return camera
    from jetcam.usb_camera import USBCamera

    camera = USBCamera(capture_device=device, width=width, height=height)
    try:
        camera.read()
        camera.running = True
    except Exception:
        close_camera(camera, kind)
        raise
    return camera


def close_camera(camera, kind):
    if kind == 'csi':
        camera.stop()
    else:
        try:
            camera.running = False
        finally:
            if hasattr(camera, 'cap'):
                camera.cap.release()


class FrameProcessor:
    def __init__(self, detector, confidence, lane_input):
        self.detector = detector
        self.confidence = confidence
        self.lane_input = lane_input
        self.visualizer = BBoxVisualization(get_cls_dict(4, CONTROL_CLASS_MAP))
        self.reset()

    def reset(self):
        self.controller = None
        self.mode = None
        self.actions = road.reset_actions()

    def inspect(self, frame):
        boxes, scores, classes = self.detector.detect(frame, self.confidence)
        return boxes, scores, classes, road.get_average_lines(frame, self.lane_input)

    def render(self, frame, results, far=None):
        boxes, scores, classes, lines = results
        annotated = self.visualizer.draw_bboxes(frame.copy(), boxes, scores, classes)
        return road.draw_lane(annotated, lines, far)

    def sign_status(self, width, results, settings, status):
        boxes, _, classes, _ = results
        threshold = settings.get('sign_size_threshold', road.SIGN_SIZE_THRESHOLD)
        return road.sign_status(boxes, classes, width, threshold, status, **road.sign_rule(settings))

    def motors(self, width, results, mode, settings):
        boxes, _, classes, lines = results
        if mode != self.mode:
            previous = self.controller
            self.controller = (DualLookaheadController(road.LOOKAHEAD_FRACTION)
                               if mode == 'dual' else SteeringController())
            if previous is not None:
                self.controller.left, self.controller.right = previous.left, previous.right
                self.controller.last_time = previous.last_time
            self.mode = mode
        for name, value in settings.items():
            if name in DEFAULTS or (mode == 'dual' and name in DUAL_DEFAULTS and name != 'far_fraction'):
                setattr(self.controller, name, value)
        self.controller.min_speed = min(self.controller.min_speed, self.controller.max_speed)
        far = settings['far_fraction'] if mode == 'dual' else None
        now = time.monotonic()
        left, right, control_status = road.lane_motor_values(lines, self.controller, now, far)
        threshold = settings.get('sign_size_threshold', road.SIGN_SIZE_THRESHOLD)
        left, right, status = road.apply_signs(
            left, right, boxes, classes, width, now, self.actions, threshold,
            track_iou=settings.get('track_iou', road.TRACK_MIN_IOU),
            track_max_gap=settings.get('track_max_gap', road.TRACK_MAX_GAP),
            **road.sign_rule(settings))
        if status in ('stop', 'rail', 'blocked'):
            self.controller.reset()
        cap = self.controller.max_output
        left, right = (max(-cap, min(value, cap)) for value in (left, right))
        return left, right, control_status if status == 'no lane' else status


def process_camera(camera, processor, get_controls, session, publish, report,
                   duration=None, metrics=None):
    """Use only fresh frames. Publish snapshots without encoding in the motor loop."""
    processor.reset()
    start = updated = time.monotonic()
    source = None
    last_status = None
    finished = threading.Event()

    def watch():
        while not finished.wait(.05):
            if time.monotonic() - updated > 2:
                session.stop()
                report('Motor watchdog | no fresh result within 2 seconds')
                return

    watchdog = None
    if session is not None:
        watchdog = threading.Thread(target=watch, name='project6-watchdog', daemon=True)
        watchdog.start()
    measured_at = time.monotonic()
    processed, inspect_ms = 0, 0.0
    try:
        while session is None or not session.stopping:
            now = time.monotonic()
            if duration is not None and now - start >= duration:
                return
            value = camera.value
            if value is None or value is source:
                if now - updated > 2:
                    raise RuntimeError('Camera did not deliver a fresh frame within 2 seconds.')
                time.sleep(.01)
                continue
            source, updated = value, now
            frame = source.copy()
            inspect_start = time.monotonic()
            results = processor.inspect(frame)
            if metrics is not None:
                measured_now = time.monotonic()
                inspect_ms += (measured_now - inspect_start) * 1000
                processed += 1
                elapsed = measured_now - measured_at
                if elapsed >= 1:
                    metrics(processed / elapsed, inspect_ms / processed)
                    measured_at, processed, inspect_ms = measured_now, 0, 0.0
            mode, settings = get_controls()
            far = settings['far_fraction'] if mode == 'dual' else None
            if session is not None:
                left, right, status = processor.motors(frame.shape[1], results, mode, settings)
                if time.monotonic() - updated > 2:
                    raise RuntimeError('Inference exceeded the 2-second motor timeout.')
                if not session.set_motors(left, right):
                    return
                sign = processor.sign_status(frame.shape[1], results, settings, status)
                if last_status != (mode, status, sign):
                    report('{} | {} | 路牌 {} | L {:.3f} R {:.3f}'.format(mode, status, sign, left, right))
                    last_status = (mode, status, sign)
                if status == 'blocked':
                    return
            publish(frame, results, far)
    finally:
        finished.set()
        if session is not None:
            session.stop()
            watchdog.join()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--environment', choices=('nano', 'local'), default='nano')
    parser.add_argument('--model', help='Nano .engine or local four-class .pt')
    parser.add_argument('--device', help='CUDA index or cpu for local inference')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path, help='Single image')
    source.add_argument('--camera', choices=('usb', 'csi'), help='JetBot camera')
    parser.add_argument('--camera-device', type=int, default=0)
    parser.add_argument('--width', type=int, default=416)
    parser.add_argument('--height', type=int, default=416)
    parser.add_argument('--confidence', type=float, default=.30)
    parser.add_argument('--lane-input', choices=('gray', 'project4_tape'), default='gray')
    parser.add_argument('--mode', choices=('single', 'dual'), default='single')
    parser.add_argument('--output', type=Path, help='Annotated image output')
    parser.add_argument('--duration', type=float, default=10, help='Camera seconds')
    parser.add_argument('--drive', action='store_true', help='Enable real motors on the Nano')
    parser.add_argument("--sign-size-mode", choices=[value for _, value in SIGN_SIZE_MODES], default="longest")
    for name, (low, high, _) in CONTROL_RANGES.items():
        parser.add_argument('--' + name.replace('_', '-'), type=float, default=TUNING_DEFAULTS[name],
                            help='{} to {}'.format(low, high))
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.environment == 'local' and (not args.model or args.camera):
        parser.error('Local mode requires --model and --image.')
    if args.drive and (not args.camera or args.environment != 'nano'):
        parser.error('--drive requires a Nano camera.')
    if not 0 <= args.confidence <= 1 or not 0 < args.duration < float('inf'):
        parser.error('Confidence must be between 0 and 1 and duration must be positive.')
    settings = {name: getattr(args, name) for name in CONTROL_RANGES}
    settings["sign_size_mode"] = args.sign_size_mode
    for name, (low, high, _) in CONTROL_RANGES.items():
        if not low <= settings[name] <= high:
            parser.error('--{} must be between {} and {}'.format(name.replace('_', '-'), low, high))
    detector = load_detector(args.environment, args.model or DEFAULT_ENGINE, args.device)
    camera = None
    session = None
    latest = []
    try:
        processor = FrameProcessor(detector, args.confidence, args.lane_input)
        if args.image:
            frame = cv2.imread(str(args.image))
            if frame is None:
                raise ValueError('Cannot read {}'.format(args.image))
            results = processor.inspect(frame)
            print([(get_cls_dict(4, CONTROL_CLASS_MAP)[int(c)], float(s))
                   for c, s in zip(results[2], results[1])])
            _, _, status = processor.motors(frame.shape[1], results, args.mode, settings)
            print('Planned action: {}'.format(status))
            latest[:] = [frame, results, settings['far_fraction'] if args.mode == 'dual' else None]
        else:
            if args.drive:
                from jetbot import Robot

                robot = Robot()
                robot.stop()
                session = DriveSession(robot, None)
            camera = open_camera(args.camera, args.camera_device, args.width, args.height)

            def publish(frame, results, far):
                latest[:] = [frame, results, far]

            process_camera(camera, processor, lambda: (args.mode, settings),
                           session, publish, print, args.duration)
        if args.output and latest and not cv2.imwrite(str(args.output), processor.render(*latest)):
            raise OSError('Cannot write {}'.format(args.output))
    finally:
        try:
            if camera is not None:
                close_camera(camera, args.camera)
        finally:
            detector.close()


if __name__ == '__main__':
    main()
