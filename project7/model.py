"""Shared image preprocessing and binary models with an optional point loss."""
import cv2
import numpy as np

SIZE = 224
ARCHITECTURES = ("resnet18", "mobilenet_v2")
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def tensor_image(frame):
    rgb = cv2.resize(frame, (SIZE, SIZE))[:, :, ::-1]
    image = (rgb.astype(np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(image.transpose(2, 0, 1))


def build(arch, pretrained=False):
    from torch import nn
    from torchvision import models

    if arch == "resnet18":
        model = models.resnet18(pretrained=pretrained)
        model.fc = nn.Linear(model.fc.in_features, 4)
    elif arch == "mobilenet_v2":
        model = models.mobilenet_v2(pretrained=pretrained)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 4)
    else:
        raise ValueError("Unknown architecture")
    return model


def augment(frame, point, rotate, blur, rng):
    height, width = frame.shape[:2]
    if rotate:
        matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2),
                                         rng.uniform(-12, 12), 1)
        frame = cv2.warpAffine(frame, matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101)
        if point is not None:
            x, y = matrix.dot((point[0] * (width - 1), point[1] * (height - 1), 1))
            point = (x / max(1, width - 1), y / max(1, height - 1))
            if not all(0 <= value <= 1 for value in point):
                point = None
    if blur:
        size = rng.choice((3, 5, 7, 9))
        angle = rng.uniform(0, np.pi)
        mid = (size - 1) // 2
        dx, dy = int(round(mid * np.cos(angle))), int(round(mid * np.sin(angle)))
        kernel = np.zeros((size, size), np.float32)
        cv2.line(kernel, (mid-dx, mid-dy), (mid+dx, mid+dy), 1, 1)
        frame = cv2.filter2D(frame, -1, kernel / kernel.sum())
    return frame, point
