"""Train Final object detection using the Project 6 data and export pipeline."""

from project6 import train as pipeline

from .classes import OBJECTS


def parser():
    result = pipeline.build_parser()
    result.description = __doc__
    result.set_defaults(output="final/runs", name="objects", model="v11", no_augment=True)
    result.add_argument("--augment", action="store_false", dest="no_augment",
                        help="Enable rotation and random-direction motion blur")
    return result


def run(args):
    if args.check_only:
        return pipeline.validate_dataset(args.dataset, class_names=OBJECTS)
    return pipeline.train(args, class_names=OBJECTS)


def main():
    result = run(parser().parse_args())
    if not isinstance(result, dict):
        print("Weights:", result)


if __name__ == "__main__":
    main()
