"""YOLO11 detection adapter for JetPack 4 / TensorRT 7.1 / 8.x / Python 3.6.

Input: a raw trtexec-built, explicit-batch engine, static batch 1, NCHW RGB.
Output: one raw decoded YOLO11 tensor (1, 4 + num_classes, num_predictions).
Export with nms=False. No Darknet/YoloLayer plugin is used.

This runtime lives at road_following/yolo11n/utils/yolo.py.
The root trt_yolo11.py re-exports it and provides the camera CLI.

Usage for the Project 6 motor callbacks:
    trt_yolo = TrtYOLO11("best_nano.engine", num_classes=4,
                         class_map=(0, 2, 1, 3))
    boxes, confs, clss = trt_yolo.detect(bgr_image, 0.3)

The mapping bridges data.yaml [stop, pedestrian, rail, blocked] to the old
controller's [stop, rail, pedestrian, blocked]. Use class_map=None to keep
the model's original IDs. This file has CPU postprocessing checks only;
GPU execution, JetBot cameras and motors require validation on the Nano.
"""

import threading
from pathlib import Path
import numpy as np


def _empty():
    return (np.empty((0, 4), dtype=np.int32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int32))


def decode_yolo11(output, image_shape, scale, padding, num_classes=4,
                  conf_th=0.3, iou_th=0.45, class_map=None, max_det=300):
    """Decode xywh/class probabilities, apply per-class NMS, restore xyxy."""
    pred = np.asarray(output)
    if pred.ndim != 3 or pred.shape[0] != 1 or pred.shape[1] != num_classes + 4:
        raise ValueError("Expected raw YOLO11 output (1, 4+classes, N), got "
                         + str(pred.shape))
    if not (0 <= conf_th <= 1 and 0 <= iou_th <= 1):
        raise ValueError("conf_th and iou_th must be between 0 and 1")
    if scale <= 0 or max_det < 1:
        raise ValueError("scale and max_det must be positive")
    mapping = None if class_map is None else np.asarray(
        class_map, dtype=np.int32)
    if mapping is not None and mapping.shape != (num_classes,):
        raise ValueError(
            "class_map must contain one output ID per model class")
    rows = pred[0].T.astype(np.float32, copy=False)
    finite = np.isfinite(rows).all(axis=1)
    rows = rows[finite]
    if not len(rows):
        return _empty()
    classes = rows[:, 4:].argmax(axis=1)
    scores = rows[np.arange(len(rows)), 4 + classes]
    keep = (scores >= conf_th) & (rows[:, 2] > 0) & (rows[:, 3] > 0)
    rows, scores, classes = rows[keep], scores[keep], classes[keep]
    if not len(rows):
        return _empty()
    boxes = np.empty((len(rows), 4), dtype=np.float32)
    boxes[:, :2] = rows[:, :2] - rows[:, 2:4] * 0.5
    boxes[:, 2:] = rows[:, :2] + rows[:, 2:4] * 0.5

    # Limit pathological workloads on a small CPU, retaining highest scores.
    if len(scores) > 30000:
        idx = scores.argsort()[::-1][:30000]
        boxes, scores, classes = boxes[idx], scores[idx], classes[idx]
    selected = []
    for class_id in np.unique(classes):
        order = np.where(classes == class_id)[0]
        order = order[np.argsort(-scores[order], kind="mergesort")]
        while len(order):
            best = order[0]
            selected.append(int(best))
            if len(order) == 1:
                break
            rest = order[1:]
            top_left = np.maximum(boxes[best, :2], boxes[rest, :2])
            bottom_right = np.minimum(boxes[best, 2:], boxes[rest, 2:])
            side = np.maximum(bottom_right - top_left, 0)
            inter = side[:, 0] * side[:, 1]
            area_best = np.prod(boxes[best, 2:] - boxes[best, :2])
            area_rest = np.prod(boxes[rest, 2:] - boxes[rest, :2], axis=1)
            union = area_best + area_rest - inter
            iou = inter / np.maximum(union, 1e-7)
            order = rest[iou <= iou_th]
    selected = np.asarray(selected, dtype=np.int32)
    selected = selected[np.argsort(-scores[selected],
                                   kind="mergesort")[:max_det]]
    boxes, scores, classes = boxes[selected], scores[selected], classes[selected]
    pad_x, pad_y = padding
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale
    height, width = image_shape[:2]
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width - 1)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height - 1)
    boxes = np.rint(boxes).astype(np.int32)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores, classes = boxes[valid], scores[valid], classes[valid]
    if mapping is not None:
        classes = mapping[classes]
    return boxes, scores.astype(np.float32), classes.astype(np.int32)


class TrtYOLO11(object):
    """Thread-serialized TensorRT 7.1.3 adapter exposing the old detect API."""

    def __init__(self, engine_path, num_classes=4, class_map=None,
                 iou_th=0.45, device=0, cuda_ctx=None):
        import tensorrt as trt
        import pycuda.driver as cuda
        self._trt, self._cuda = trt, cuda
        self._lock = threading.Lock()
        self._closed = False
        self._buffers = []
        self.num_classes = int(num_classes)
        self.class_map = class_map
        self.iou_th = float(iou_th)
        if self.num_classes < 1 or not (0 <= self.iou_th <= 1):
            raise ValueError("Invalid class count or IoU threshold")
        if class_map is not None and len(class_map) != self.num_classes:
            raise ValueError("class_map must have num_classes entries")
        if str(trt.__version__).split(".")[0] not in ("7", "8"):
            raise RuntimeError("Requires TensorRT 7.x or 8.x; rebuild the engine on this Nano")
        cuda.init()
        self._owns_cuda_context = cuda_ctx is None
        self._cuda_context = (cuda.Device(device).retain_primary_context()
                              if cuda_ctx is None else cuda_ctx)
        self._cuda_context.push()
        try:
            self._logger = trt.Logger(trt.Logger.WARNING)
            self._runtime = trt.Runtime(self._logger)
            with open(engine_path, "rb") as handle:
                self._engine = self._runtime.deserialize_cuda_engine(
                    handle.read())
            if self._engine is None:
                raise RuntimeError(
                    "Cannot load engine; rebuild on target Nano/TRT")
            if self._engine.has_implicit_batch_dimension:
                raise ValueError(
                    "Expected explicit-batch engine exported from ONNX")
            inputs = [i for i in range(self._engine.num_bindings)
                      if self._engine.binding_is_input(i)]
            outputs = [i for i in range(self._engine.num_bindings)
                       if not self._engine.binding_is_input(i)]
            if len(inputs) != 1 or len(outputs) != 1:
                raise ValueError(
                    "Expected exactly one input and one raw output")
            self._input_index, self._output_index = inputs[0], outputs[0]
            self._bindings = [0] * self._engine.num_bindings
            for i in range(self._engine.num_bindings):
                shape = tuple(self._engine.get_binding_shape(i))
                if any(dim <= 0 for dim in shape):
                    raise ValueError(
                        "Static shapes required; export dynamic=False")
                if self._engine.get_binding_format(i) != trt.TensorFormat.LINEAR:
                    raise ValueError(
                        "Expected LINEAR input/output binding format")
                dtype = np.dtype(trt.nptype(self._engine.get_binding_dtype(i)))
                if dtype not in (np.dtype("float32"), np.dtype("float16")):
                    raise ValueError(
                        "Expected floating-point input/output binding")
                host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
                allocation = cuda.mem_alloc(host.nbytes)
                self._buffers.append((host, allocation, shape, dtype))
                self._bindings[i] = int(allocation)
            inp = self._buffers[self._input_index]
            out = self._buffers[self._output_index]
            if len(inp[2]) != 4 or inp[2][:2] != (1, 3):
                raise ValueError("Expected input shape (1, 3, H, W)")
            if (len(out[2]) != 3 or out[2][0] != 1 or
                    out[2][1] != self.num_classes + 4):
                raise ValueError(
                    "Expected output (1, 4+classes, N), nms=False")
            self.height, self.width = inp[2][2:]
            self._context = self._engine.create_execution_context()
            if self._context is None:
                raise RuntimeError(
                    "TensorRT could not create execution context")
            self._stream = cuda.Stream()
        except BaseException:
            # Destroy TensorRT objects while the CUDA context is still current.
            self._context = None
            for _, allocation, _, _ in self._buffers:
                allocation.free()
            self._buffers = []
            self._engine = None
            self._runtime = None
            self._closed = True
            self._cuda_context.pop()
            if self._owns_cuda_context:
                self._cuda_context.detach()
            raise
        else:
            self._cuda_context.pop()

    def detect(self, img, conf_th=0.3):
        import cv2
        if not 0 <= conf_th <= 1:
            raise ValueError("conf_th must be between 0 and 1")
        if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("img must be an HxWx3 BGR NumPy array")
        if img.dtype != np.uint8 or min(img.shape[:2]) <= 0:
            raise ValueError("img must be a non-empty uint8 BGR image")
        original_h, original_w = img.shape[:2]
        scale = min(float(self.width) / original_w,
                    float(self.height) / original_h)
        new_w = max(1, int(round(original_w * scale)))
        new_h = max(1, int(round(original_h * scale)))
        pad_left = (self.width - new_w) // 2
        pad_top = (self.height - new_h) // 2
        resized = cv2.resize(img, (new_w, new_h),
                             interpolation=cv2.INTER_LINEAR)
        letterbox = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        letterbox[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
        tensor = letterbox[:, :, ::-
                           1].transpose(2, 0, 1)[None].astype(np.float32)
        tensor /= 255.0
        with self._lock:
            if self._closed:
                raise RuntimeError("Detector is closed")
            self._cuda_context.push()
            try:
                inp = self._buffers[self._input_index]
                out = self._buffers[self._output_index]
                np.copyto(inp[0], tensor.ravel().astype(inp[3], copy=False))
                self._cuda.memcpy_htod_async(inp[1], inp[0], self._stream)
                ok = self._context.execute_async_v2(
                    self._bindings, self._stream.handle)
                if not ok:
                    raise RuntimeError("TensorRT execute_async_v2 failed")
                self._cuda.memcpy_dtoh_async(out[0], out[1], self._stream)
                self._stream.synchronize()
                output = out[0].reshape(out[2]).copy()
            finally:
                self._cuda_context.pop()
        return decode_yolo11(output, img.shape, scale, (pad_left, pad_top),
                             self.num_classes, conf_th, self.iou_th, self.class_map)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._cuda_context.push()
            try:
                self._stream.synchronize()
                self._context = None
                for _, allocation, _, _ in self._buffers:
                    allocation.free()
                self._buffers = []
                self._stream = None
                self._engine = None
                self._runtime = None
                self._closed = True
            finally:
                self._cuda_context.pop()
            if self._owns_cuda_context:
                self._cuda_context.detach()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class TRT_YOLO(TrtYOLO11):
    """Preserve the original ZIP's TRT_YOLO(model, input_shape, categories).

    A model basename such as "best_nano" resolves to yolo/best_nano.engine.
    An explicit .engine/.trt path is also accepted. A YOLOv4 plugin engine
    is incompatible and will fail the static YOLO11 output checks.
    cuda_ctx, when supplied, remains owned by the caller.
    """

    def __init__(self, model, input_shape=None, category_num=4, cuda_ctx=None,
                 class_map=None, iou_th=0.45, device=0):
        package_dir = Path(__file__).resolve().parent.parent
        path = Path(model).expanduser()
        if not path.suffix:
            if path.parent != Path('.'):
                raise ValueError(
                    'Use an explicit .engine path for a directory')
            path = package_dir / 'yolo' / (path.name + '.engine')
        elif path.suffix.lower() not in ('.engine', '.trt'):
            raise ValueError('Expected a raw TensorRT .engine or .trt file')
        elif not path.is_absolute() and not path.is_file():
            path = package_dir / path
        if not path.is_file():
            raise FileNotFoundError(str(path))
        super(TRT_YOLO, self).__init__(str(path), num_classes=category_num,
                                       class_map=class_map, iou_th=iou_th,
                                       device=device, cuda_ctx=cuda_ctx)
        self.model = str(model)
        self.category_num = int(category_num)
        actual_shape = (self.height, self.width)
        if input_shape is not None and tuple(input_shape) != actual_shape:
            self.close()
            raise ValueError('input_shape %s does not match engine %s' %
                             (input_shape, actual_shape))
        self.input_shape = actual_shape
