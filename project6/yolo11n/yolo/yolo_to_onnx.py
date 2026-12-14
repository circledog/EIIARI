"""Export the trained four-class YOLO11n on a PC/Colab, not on Nano.

Replaces the old Darknet .cfg/.weights converter with Ultralytics export.
"""
import argparse
import shutil
from pathlib import Path

CLASS_NAMES = ['stop', 'pedestrian', 'rail', 'blocked']


def check_onnx(path, class_names=CLASS_NAMES):
    import onnx
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    opsets = {op.domain: op.version for op in model.opset_import}
    inputs = [[d.dim_value for d in x.type.tensor_type.shape.dim]
              for x in model.graph.input]
    outputs = [[d.dim_value for d in x.type.tensor_type.shape.dim]
               for x in model.graph.output]
    if opsets.get('', opsets.get('ai.onnx')) != 12:
        raise ValueError('Exporter did not produce opset 12; check its environment')
    if inputs != [[1, 3, 320, 320]] or outputs != [[1, 4 + len(class_names), 2100]]:
        raise ValueError('Expected static 320 RGB input and raw YOLO output matching class count')
    print('ONNX checked:', opsets, inputs, outputs)


def export_onnx(weights, class_names=CLASS_NAMES):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if [model.names[i] for i in range(len(model.names))] != list(class_names):
        raise ValueError('Model class order differs from the expected training IDs')
    exported = Path(model.export(format='onnx', imgsz=320, batch=1,
                                dynamic=False, opset=12, simplify=False,
                                nms=False, device='cpu'))
    check_onnx(exported, class_names=class_names)
    return exported


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', required=True, help='Your trained best.pt')
    parser.add_argument('--output', help='Optional destination for best.onnx')
    args = parser.parse_args(argv)
    if not Path(args.weights).is_file():
        parser.error('Weights file does not exist: ' + args.weights)
    exported = export_onnx(args.weights)
    destination = Path(args.output) if args.output else exported
    if destination.resolve() != exported.resolve():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(exported), str(destination))
    print('Saved:', destination)


if __name__ == '__main__':
    main()
