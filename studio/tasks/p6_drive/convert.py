"""Build and validate a Project 6 engine on the same Nano that will run it."""

import os
import subprocess
import sys

import numpy as np

from project6.yolo11n.utils.yolo import TRT_YOLO


def main(trtexec, source, destination):
    temporary = destination + ".building.engine"
    try:
        subprocess.run([trtexec, "--onnx=" + source, "--explicitBatch",
                        "--saveEngine=" + temporary, "--fp16", "--workspace=256"], check=True)
        with TRT_YOLO(temporary, category_num=4) as detector:
            if (detector.height, detector.width) != (320, 320):
                raise ValueError("Project 6 needs a static 320x320 input")
            detector.detect(np.zeros((320, 320, 3), dtype=np.uint8))
        os.replace(temporary, destination)
        print("Project 6 engine is ready", flush=True)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


if __name__ == "__main__":
    main(*sys.argv[1:])
