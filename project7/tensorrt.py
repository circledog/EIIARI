"""Build and run Project 7's static classification engine on Jetson Nano."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from .model import SIZE, tensor_image


class Classifier:
    def __init__(self, filename):
        import pycuda.driver as cuda
        import tensorrt as trt
        self.cuda = cuda
        self.buffers = []
        cuda.init()
        self.context = cuda.Device(0).retain_primary_context()
        self.context.push()
        try:
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(Path(filename).read_bytes())
            if self.engine is None or self.engine.has_implicit_batch_dimension or self.engine.num_bindings != 2:
                raise ValueError("Expected a static explicit-batch Project 7 engine")
            inputs = [i for i in range(2) if self.engine.binding_is_input(i)]
            if len(inputs) != 1:
                raise ValueError("Expected one image input")
            self.input_index = inputs[0]
            self.output_index = 1 - self.input_index
            for index in range(2):
                shape = tuple(self.engine.get_binding_shape(index))
                expected = (1, 3, SIZE, SIZE) if index == self.input_index else (1, 4)
                if shape != expected or self.engine.get_binding_format(index) != trt.TensorFormat.LINEAR:
                    raise ValueError("Unexpected Project 7 engine shape or layout")
                data = np.empty(shape, dtype=trt.nptype(self.engine.get_binding_dtype(index)))
                if data.dtype not in (np.dtype("float16"), np.dtype("float32")):
                    raise ValueError("Expected a float Project 7 engine")
                self.buffers.append((data, cuda.mem_alloc(data.nbytes)))
            self.execution = self.engine.create_execution_context()
            if self.execution is None:
                raise RuntimeError("Cannot start TensorRT execution")
        except BaseException:
            try:
                self._release()
            finally:
                self.context.pop()
                self.context.detach()
            raise
        else:
            self.context.pop()

    def predict(self, frame):
        self.context.push()
        try:
            image, image_gpu = self.buffers[self.input_index]
            result, result_gpu = self.buffers[self.output_index]
            np.copyto(image[0], tensor_image(frame), casting="unsafe")
            self.cuda.memcpy_htod(image_gpu, image)
            if not self.execution.execute_v2([int(address) for _, address in self.buffers]):
                raise RuntimeError("TensorRT inference failed")
            self.cuda.memcpy_dtoh(result, result_gpu)
            logits = result[0, :2].astype(np.float32)
            values = np.exp(logits - logits.max())
            return float(values[1] / values.sum())
        finally:
            self.context.pop()

    def _release(self):
        self.execution = None
        for _, address in self.buffers:
            address.free()
        self.buffers.clear()
        self.engine = self.runtime = self.logger = None

    def close(self):
        self.context.push()
        try:
            self._release()
        finally:
            self.context.pop()
            self.context.detach()


def convert(source, dest, trtexec=None):
    source, dest = Path(source), Path(dest)
    if not source.is_file() or source.suffix.lower() != ".onnx" or source.resolve() == dest.resolve():
        raise ValueError("Select an ONNX input and a separate engine output")
    tool = trtexec or shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(dest.parent)) as temp:
        candidate = Path(temp) / "model.engine"
        subprocess.run([tool, "--onnx=" + str(source), "--saveEngine=" + str(candidate),
                        "--explicitBatch", "--fp16", "--workspace=256"], check=True)
        model = Classifier(candidate)
        try:
            if not 0 <= model.predict(np.zeros((SIZE, SIZE, 3), np.uint8)) <= 1:
                raise ValueError("Engine returned invalid classification scores")
        finally:
            model.close()
        os.replace(str(candidate), str(dest))
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--trtexec")
    args = parser.parse_args()
    print(convert(args.onnx, args.engine, args.trtexec))
