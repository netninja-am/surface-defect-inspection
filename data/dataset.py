"""
PyTorch Datasets and DataLoaders for Surface Defect Tasks:
- Classification (Multi-class defect categorization)
- Segmentation (Pixel-level defect mask extraction)
- Detection (Bounding box defect localization)
"""

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T


# Default Normalization for ImageNet / standard RGB
DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


def get_classification_transforms(
    img_size: Tuple[int, int] = (200, 200), is_train: bool = True
) -> T.Compose:
    """Standard transformations for classification pipeline."""
    if is_train:
        return T.Compose([
            T.Resize(img_size),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.ColorJitter(brightness=0.1, contrast=0.1),
            T.ToTensor(),
            T.Normalize(mean=DEFAULT_MEAN, std=DEFAULT_STD),
        ])
    return T.Compose([
        T.Resize(img_size),
        T.ToTensor(),
        T.Normalize(mean=DEFAULT_MEAN, std=DEFAULT_STD),
    ])


class SurfaceDefectClassificationDataset(Dataset):
    """
    Dataset for multi-class surface defect classification.
    Returns: (image_tensor, label_int)
    """

    def __init__(
        self,
        records: List[Dict],
        transform: Optional[Callable] = None,
        img_size: Tuple[int, int] = (200, 200),
    ):
        self.records = records
        self.transform = transform or get_classification_transforms(img_size=img_size, is_train=False)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        rec = self.records[idx]
        img_path = rec["file_name"]
        image = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = int(rec["class_id"])
        return image, label


class SurfaceDefectSegmentationDataset(Dataset):
    """
    Dataset for pixel-level surface defect segmentation.
    Returns: (image_tensor, mask_tensor) where mask has shape (1, H, W).
    """

    def __init__(
        self,
        records: List[Dict],
        img_size: Tuple[int, int] = (200, 200),
        is_train: bool = False,
    ):
        self.records = records
        self.img_size = img_size
        self.is_train = is_train

        self.img_transform = T.Compose([
            T.Resize(img_size),
            T.ToTensor(),
            T.Normalize(mean=DEFAULT_MEAN, std=DEFAULT_STD),
        ])
        self.mask_transform = T.Compose([
            T.Resize(img_size, interpolation=T.InterpolationMode.NEAREST),
            T.ToTensor(),
        ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        img = Image.open(rec["file_name"]).convert("RGB")
        mask = Image.open(rec["mask_name"]).convert("L")

        img_tensor = self.img_transform(img)
        mask_tensor = self.mask_transform(mask)
        # Binarize mask: > 0.5 becomes 1.0
        mask_tensor = (mask_tensor > 0.5).float()

        return img_tensor, mask_tensor


class SurfaceDefectDetectionDataset(Dataset):
    """
    Dataset for defect bounding box object detection.
    Returns: (image_tensor, target_dict)
    target_dict contains 'boxes' [x1, y1, x2, y2], 'labels', 'image_id', 'area'.
    """

    def __init__(
        self,
        records: List[Dict],
        img_size: Tuple[int, int] = (200, 200),
    ):
        self.records = records
        self.img_size = img_size
        self.transform = T.Compose([
            T.Resize(img_size),
            T.ToTensor(),
            T.Normalize(mean=DEFAULT_MEAN, std=DEFAULT_STD),
        ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rec = self.records[idx]
        img = Image.open(rec["file_name"]).convert("RGB")
        orig_w, orig_h = img.size
        target_w, target_h = self.img_size

        img_tensor = self.transform(img)

        # Scale bbox to target size
        x1, y1, x2, y2 = rec["bbox"]
        sx = target_w / float(orig_w)
        sy = target_h / float(orig_h)
        scaled_box = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]

        if rec["class_name"] == "normal" or (x2 <= x1 or y2 <= y1):
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            area = torch.zeros((0,), dtype=torch.float32)
        else:
            boxes = torch.tensor([scaled_box], dtype=torch.float32)
            labels = torch.tensor([rec["class_id"]], dtype=torch.int64)
            area = torch.tensor([(scaled_box[2] - scaled_box[0]) * (scaled_box[3] - scaled_box[1])], dtype=torch.float32)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "area": area,
        }
        return img_tensor, target


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_split_records(splits_path: str = "data/splits.json") -> Dict[str, List[Dict]]:
    """Loads pre-generated train/val/test splits."""
    p = Path(splits_path)
    if not p.exists():
        p = PROJECT_ROOT / splits_path
    if not p.exists():
        raise FileNotFoundError(f"Splits file not found at {splits_path}. Run data/prepare_data.py first!")
    with open(p, "r") as f:
        return json.load(f)


def get_dataloaders(
    task: str = "classification",
    splits_path: str = "data/splits.json",
    batch_size: int = 16,
    img_size: Tuple[int, int] = (200, 200),
    num_workers: int = 0,
) -> Dict[str, DataLoader]:
    """
    Factory function to construct DataLoaders for train, val, and test splits.
    """
    splits = load_split_records(splits_path)
    loaders = {}

    for split_name in ["train", "val", "test"]:
        records = splits[split_name]
        is_train = split_name == "train"

        if task == "classification":
            transform = get_classification_transforms(img_size=img_size, is_train=is_train)
            dataset = SurfaceDefectClassificationDataset(records, transform=transform, img_size=img_size)
            loaders[split_name] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=is_train,
                num_workers=num_workers,
            )
        elif task == "segmentation":
            dataset = SurfaceDefectSegmentationDataset(records, img_size=img_size, is_train=is_train)
            loaders[split_name] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=is_train,
                num_workers=num_workers,
            )
        elif task == "detection":
            dataset = SurfaceDefectDetectionDataset(records, img_size=img_size)
            # Custom collate for detection bounding boxes
            loaders[split_name] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=is_train,
                num_workers=num_workers,
                collate_fn=lambda batch: tuple(zip(*batch)),
            )
        else:
            raise ValueError(f"Unknown task: {task}. Must be 'classification', 'segmentation', or 'detection'.")

    return loaders

