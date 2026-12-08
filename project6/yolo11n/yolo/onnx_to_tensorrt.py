"""Build a raw YOLO11n TensorRT 7/8 engine on the target Jetson Nano.

Uses TensorRT's ONNX parser directly. No yolo_layer plugin is loaded.
"""
import argparse
import os
from pathlib import Path


def build_engine(onnx_path, engine_path, fp16=False, workspace=256, verbose=False):
    import tensorrt as trt
    if str(trt.__version__).split('.')[0] not in ('7', '8'):
        raise RuntimeError('This builder targets TensorRT 7.x / 8.x on the Nano')
    if workspace < 1:
        raise ValueError('workspace must be a positive number of MiB')
    source, destination = Path(onnx_path), Path(engine_path)
    if not source.is_file():
        raise FileNotFoundError(str(source))
    if source.resolve() == destination.resolve():
        raise ValueError('ONNX source and engine destination must differ')
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.INFO)
    explicit = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    with trt.Builder(logger) as builder, builder.create_network(explicit) as network, \
            trt.OnnxParser(network, logger) as parser:
        if not parser.parse(source.read_bytes()):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError('ONNX parsing failed:\n' + '\n'.join(errors))
        if network.num_inputs != 1 or network.num_outputs != 1:
            raise ValueError('Expected one image input and one raw YOLO11 output')
        input_shape = tuple(network.get_input(0).shape)
        output_shape = tuple(network.get_output(0).shape)
        if input_shape != (1, 3, 320, 320) or output_shape != (1, 8, 2100):
            raise ValueError('Expected input (1,3,320,320), output (1,8,2100); got %s / %s'
                             % (input_shape, output_shape))
        config = builder.create_builder_config()
        config.max_workspace_size = int(workspace) * (1 << 20)
        if fp16:
            if not builder.platform_has_fast_fp16:
                raise RuntimeError('Fast FP16 is unavailable on this device')
            config.set_flag(trt.BuilderFlag.FP16)
        if hasattr(builder, 'build_serialized_network'):
            serialized = builder.build_serialized_network(network, config)
        else:
            engine = builder.build_engine(network, config)
            serialized = None if engine is None else engine.serialize()
        if serialized is None:
            raise RuntimeError('TensorRT engine build failed; inspect the log above')
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Keep an existing usable engine intact if writing is interrupted.
        temporary = destination.with_name(destination.name + '.building')
        try:
            temporary.write_bytes(bytes(serialized))
            os.replace(str(temporary), str(destination))
        finally:
            if temporary.exists():
                temporary.unlink()
    print('Saved:', destination, 'TensorRT:', trt.__version__)
    print('Input:', input_shape, 'Output:', output_shape)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx', default='yolo/best.onnx')
    parser.add_argument('--engine', default='yolo/best_nano.engine')
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--workspace', type=int, default=256, help='Builder workspace in MiB')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args(argv)
    build_engine(args.onnx, args.engine, args.fp16, args.workspace, args.verbose)


if __name__ == '__main__':
    main()
