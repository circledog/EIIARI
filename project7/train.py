"""Train on JetBot, PC, or Colab. Input is an unpacked free/blocked dataset."""
import argparse
import json
from pathlib import Path
import random

import cv2

from .data import CLASSES, read_point, split_samples
from .model import ARCHITECTURES, SIZE, augment, build, tensor_image


class Dataset:
    def __init__(self, rows, rotate=False, blur=False):
        self.rows, self.rotate, self.blur = rows, rotate, blur

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import numpy as np
        path, label = self.rows[index]
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError("Unreadable image: " + str(path))
        point = read_point(path, frame.shape[1], frame.shape[0])
        frame, point = augment(frame, point, self.rotate, self.blur, random)
        return tensor_image(frame), label, np.array(point or (0, 0), dtype=np.float32), point is not None


def loss_for(output, label, xy, marked):
    import torch
    loss = torch.nn.functional.cross_entropy(output[:, :2], label)
    if marked.any().item():
        loss = loss + torch.nn.functional.smooth_l1_loss(output[marked, 2:].sigmoid(), xy[marked])
    return loss


def fit(args, report=print):
    import torch
    if args.epochs < 1 or args.batch < 1:
        raise ValueError("Epochs and batch must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in the selected Python environment")
    train, validation = split_samples(args.dataset, args.seed)
    datasets = [Dataset(train, args.rotate, args.motion_blur), Dataset(validation)]
    loaders = [torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=(index == 0),
                                           num_workers=0) for index, ds in enumerate(datasets)]
    model = build(args.arch, args.pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    best = -1
    marked_count = sum(path.name.startswith("xy_") for path, _ in train)
    report("train {} | validation {} | marked train {} | {}".format(
        len(train), len(validation), marked_count, device))
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, labels, points, marked in loaders[0]:
            optimizer.zero_grad()
            prediction = model(images.to(device))
            loss = loss_for(prediction, labels.to(device), points.to(device), marked.to(device))
            loss.backward()
            optimizer.step()
        model.eval()
        confusion = [[0, 0], [0, 0]]
        with torch.no_grad():
            for images, labels, _, _ in loaders[1]:
                predictions = model(images.to(device))[:, :2].argmax(1).cpu().tolist()
                for label, prediction in zip(labels.tolist(), predictions):
                    confusion[label][prediction] += 1
        recalls = [confusion[index][index] / sum(confusion[index]) for index in range(2)]
        balanced = sum(recalls) / 2
        history.append({"epoch": epoch, "balanced_accuracy": balanced, "confusion": confusion})
        report("Epoch {}/{} | balanced accuracy {:.1%} | blocked recall {:.1%}".format(
            epoch, args.epochs, balanced, recalls[1]))
        if balanced > best:
            best = balanced
            torch.save({"arch": args.arch, "weights": model.state_dict(), "marked_train": marked_count},
                       str(output / "best.pth"))
    (output / "metrics.json").write_text(json.dumps({"classes": CLASSES, "history": history}, indent=2))
    export(output / "best.pth", output / "best.onnx")
    return output


def export(checkpoint, destination):
    import torch
    saved = torch.load(str(checkpoint), map_location="cpu")
    model = build(saved["arch"])
    model.load_state_dict(saved["weights"])
    model.eval()
    options = {"export_params": True, "opset_version": 11, "input_names": ["image"],
               "output_names": ["result"]}
    # New exporter versions default to dynamo, which cannot target the Nano's parser reliably.
    import inspect
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        options["dynamo"] = False
    torch.onnx.export(model, torch.zeros(1, 3, SIZE, SIZE), str(destination), **options)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--arch", choices=ARCHITECTURES, default="mobilenet_v2")
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--rotate", action="store_true")
    p.add_argument("--motion-blur", action="store_true")
    return p


if __name__ == "__main__":
    fit(parser().parse_args())
