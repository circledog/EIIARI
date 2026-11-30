"""YOLO11n image/video/camera demo, following the original trt_yolo.py.

Import TrtYOLO11 or TRT_YOLO from here, or use the original utils.yolo path.
TensorRT and PyCUDA are imported only when a detector is initialized.
"""
import argparse
import time
from pathlib import Path

from utils.yolo import TrtYOLO11, TRT_YOLO, decode_yolo11

__all__ = ['TrtYOLO11', 'TRT_YOLO', 'decode_yolo11']


def parse_args(argv=None):
    from utils.camera import add_camera_args
    parser = add_camera_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument('-m', '--model', default='yolo/best_nano.engine',
                        help='Engine path or basename such as best_nano')
    parser.add_argument('-c', '--category_num', type=int, default=4)
    parser.add_argument('--conf-th', type=float, default=0.3)
    parser.add_argument('--control-ids', action='store_true',
                        help='Map pedestrian/rail to the legacy controller IDs')
    parser.add_argument('--no-display', action='store_true',
                        help='Skip OpenCV windows, useful for a remote terminal')
    parser.add_argument('--output', help='Save the annotated --image result')
    args = parser.parse_args(argv)
    sources = [args.image is not None, args.video is not None,
               args.rtsp is not None, args.usb is not None,
               args.onboard is not None]
    if sum(sources) != 1:
        parser.error('Choose exactly one of --image/--video/--usb/--onboard/--rtsp')
    if args.category_num < 1 or not 0 <= args.conf_th <= 1:
        parser.error('Invalid category count or confidence threshold')
    if args.control_ids and args.category_num != 4:
        parser.error('--control-ids requires four road-sign classes')
    if args.output and not args.image:
        parser.error('--output is supported with --image')
    return args


def main(argv=None):
    args = parse_args(argv)
    import cv2
    from utils.camera import Camera
    from utils.visualization import BBoxVisualization
    from utils.yolo_classes import get_cls_dict, CONTROL_CLASS_MAP
    from utils.display import show_fps

    mapping = CONTROL_CLASS_MAP if args.control_ids else None
    names = get_cls_dict(args.category_num, mapping)
    vis = BBoxVisualization(names)
    detector, cam = None, None
    try:
        detector = TRT_YOLO(args.model, category_num=args.category_num,
                            class_map=mapping)
        cam = Camera(args)
        if not cam.isOpened():
            raise RuntimeError('Cannot open the selected image/camera/video')
        while True:
            frame = cam.read()
            if frame is None:
                break
            started = time.monotonic()
            boxes, confs, clss = detector.detect(frame, args.conf_th)
            result = vis.draw_bboxes(frame.copy(), boxes, confs, clss)
            if args.image:
                print([(names[int(c)], float(s), b.tolist())
                       for b, s, c in zip(boxes, confs, clss)])
                if args.output:
                    destination = Path(args.output)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(destination), result):
                        raise RuntimeError('Cannot write ' + str(destination))
                    print('Saved:', destination)
            if not args.no_display:
                elapsed = time.monotonic() - started
                # This excludes camera acquisition, as labelled in the window.
                result = show_fps(result, 1.0 / max(elapsed, 1e-6))
                cv2.imshow('YOLO11n (processing FPS)', result)
                key = cv2.waitKey(0 if args.image else 1) & 0xff
                if key in (27, ord('q')):
                    break
            if args.image:
                break
    except KeyboardInterrupt:
        print('Stopped.')
    finally:
        if cam is not None:
            cam.release()
        if detector is not None:
            detector.close()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
