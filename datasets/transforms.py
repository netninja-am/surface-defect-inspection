"""Synchronized image/box/mask augmentation and coordinate restoration metadata.

Implementation pending.
"""
from torchvision import transforms

from config import IMAGE_SIZE


def get_classification_transform(training=False):
    operations = [
        transforms.ToPILImage(),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    ]

    if training:
        operations.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
        ])

    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return transforms.Compose(operations)