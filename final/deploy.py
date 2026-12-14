"""Validate a Final ONNX and build a JetBot engine without moving motors."""
import argparse
from pathlib import Path
import tempfile

from project6.yolo11n.yolo.yolo_to_onnx import check_onnx
from project7.team.runtime.build_engine import build_engine
from project7.team.runtime.trt_detector import TrtYOLO11

from .classes import OBJECTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--engine", required=True)
    args = parser.parse_args()
    # The old Nano image may not have an ONNX Python wheel.
    try:
        check_onnx(args.onnx, OBJECTS)
    except ModuleNotFoundError as error:
        if error.name != "onnx":
            raise
        print("Nano 未裝 onnx，改用 TensorRT 載入及實際推論驗證。")
    destination = Path(args.engine)
    destination.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np
    with tempfile.TemporaryDirectory(dir=str(destination.parent)) as directory:
        candidate = Path(directory) / "final.engine"
        path = build_engine(args.onnx, candidate, fp16=True, workspace=256)
        detector = TrtYOLO11(path, num_classes=len(OBJECTS))
        try:
            detector.detect(np.zeros((240, 320, 3), dtype=np.uint8), .5)
        finally:
            detector.close()
        candidate.replace(destination)


if __name__ == "__main__":
    main()
