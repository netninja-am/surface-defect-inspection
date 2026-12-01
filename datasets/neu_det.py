"""NEU-DET image/XML loading for classification and detection.

Implementation pending.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2

from config import (
    NEU_IMAGES,
    NEU_ANNOTATIONS,
    CLASS_TO_ID,
    NEU_CLASSES,
    SPLIT_MANIFEST,
    BATCH_SIZE,
    NUM_WORKERS,
    SEED,
    IMAGE_SIZE,
)


class NEUDataset:
    def __init__(self):
        self.annotation_files = sorted(NEU_ANNOTATIONS.glob("*.xml"))

        if not self.annotation_files:
            raise FileNotFoundError(
                f"No XML annotations found in {NEU_ANNOTATIONS}"
            )

        # Match images by filename stem, regardless of image extension.
        self.image_paths = {}

        for path in NEU_IMAGES.iterdir():
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                if path.stem in self.image_paths:
                    raise ValueError(f"Duplicate image name: {path.stem}")

                self.image_paths[path.stem] = path

    def __len__(self):
        return len(self.annotation_files)

    def __getitem__(self, index):
        annotation_path = self.annotation_files[index]
        root = ET.parse(annotation_path).getroot()

        filename = root.findtext("filename")
        image_id = (
            Path(filename.replace("\\", "/")).stem
            if filename
            else annotation_path.stem
        )

        if image_id not in self.image_paths:
            raise FileNotFoundError(
                f"No image matching {annotation_path.name}"
            )

        image_path = self.image_paths[image_id]
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        height, width = image.shape[:2]

        xml_width = int(root.findtext("size/width"))
        xml_height = int(root.findtext("size/height"))

        if (width, height) != (xml_width, xml_height):
            raise ValueError(
                f"Image/XML dimensions differ: {annotation_path.name}"
            )

        boxes = []
        labels = []

        for obj in root.findall("object"):
            label = obj.findtext("name", "").strip()

            if label not in CLASS_TO_ID:
                raise ValueError(f"Unknown defect label: {label}")

            box = obj.find("bndbox")

            if box is None:
                raise ValueError(
                    f"Missing bounding box: {annotation_path.name}"
                )

            xmin, ymin, xmax, ymax = [
                int(box.findtext(key))
                for key in ("xmin", "ymin", "xmax", "ymax")
            ]

            if not (
                0 <= xmin < xmax <= width
                and 0 <= ymin < ymax <= height
            ):
                raise ValueError(
                    f"Invalid box in {annotation_path.name}"
                )

            # Preserve XML coordinates for this initial inspection.
            boxes.append((xmin, ymin, xmax, ymax))
            labels.append(label)

        if not boxes:
            raise ValueError(
                f"No defect objects found: {annotation_path.name}"
            )

        return {
            "image_id": image_id,
            "image": image,
            "boxes": boxes,
            "labels": labels,
        }



import hashlib
import json
import torch
from torch.utils.data import Dataset, DataLoader
from datasets.transforms import get_classification_transform

class NEUClassificationDataset(Dataset):
    def __init__(self, split="train"):
        if split not in {"train", "val", "test"}:
            raise ValueError("Split must be train, val or test")

        manifest = json.loads(
            SPLIT_MANIFEST.read_text(encoding="utf-8")
        )

        if manifest["class_order"] != list(NEU_CLASSES):
            raise ValueError("Manifest class order differs from config")

        self.records = manifest["splits"][split]
        self.raw_dataset = NEUDataset()

        self.transform = get_classification_transform(
            training=(split == "train")
        )

        # Match manifest image IDs to the original XML records.
        self.index_by_id = {}

        for index, annotation_path in enumerate(
            self.raw_dataset.annotation_files
        ):
            root = ET.parse(annotation_path).getroot()
            filename = root.findtext("filename")

            image_id = (
                Path(filename.replace("\\", "/")).stem
                if filename
                else annotation_path.stem
            )

            if image_id in self.index_by_id:
                raise ValueError(f"Repeated image ID: {image_id}")

            self.index_by_id[image_id] = index

        for record in self.records:
            if record["image_id"] not in self.index_by_id:
                raise ValueError(
                    f"Manifest image missing: {record['image_id']}"
                )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        raw_index = self.index_by_id[record["image_id"]]
        sample = self.raw_dataset[raw_index]

        # Detect changes to labels after the split was saved.
        if sorted(set(sample["labels"])) != record["labels"]:
            raise ValueError(
                f"Labels changed: {record['image_id']}"
            )

        image = sample["image"]

        # Detect changes to image content after splitting.
        digest = hashlib.sha256()
        digest.update(str(image.shape).encode("utf-8"))
        digest.update(str(image.dtype).encode("utf-8"))
        digest.update(image.tobytes())

        if digest.hexdigest() != record["pixel_sha256"]:
            raise ValueError(
                f"Image content changed: {record['image_id']}"
            )

        # OpenCV reads BGR; the model expects RGB.
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = self.transform(image)

        target = torch.zeros(len(NEU_CLASSES), dtype=torch.float32)

        for label in record["labels"]:
            target[CLASS_TO_ID[label]] = 1.0

        return image, target


def build_loader(split="train"):
    dataset = NEUClassificationDataset(split)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=(split == "train"),
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
        drop_last=False,
    )


def check_training_batch():
    torch.manual_seed(SEED)

    loader = build_loader("train")
    images, targets = next(iter(loader))

    assert images.shape[1:] == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert targets.shape == (images.shape[0], len(NEU_CLASSES))
    assert images.dtype == torch.float32
    assert targets.dtype == torch.float32
    assert torch.isfinite(images).all()
    assert ((targets == 0) | (targets == 1)).all()
    assert (targets.sum(dim=1) >= 1).all()

    print("Training samples:", len(loader.dataset))
    print("Training batches:", len(loader))
    print("Image batch shape:", images.shape)
    print("Target batch shape:", targets.shape)
    print("Image dtype:", images.dtype)
    print("Target dtype:", targets.dtype)
    print("First target:", targets[0].tolist())
    print("Batch checks passed.")

if __name__ == "__main__":
    check_training_batch()

class NEUDetectionDataset(Dataset):
    """Detection adapter: RGB /255, original size, XML xyxy preserved.

    Labels 1..6 are defects; 0 is reserved for background.
    No augmentation, resizing, normalization, or split changes here.
    """
    def __init__(self, split="train"):
        if split not in {"train", "val", "test"}:
            raise ValueError("Split must be train, val or test")
        manifest_bytes = SPLIT_MANIFEST.read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest["class_order"] != list(NEU_CLASSES):
            raise ValueError("Manifest class order differs from config")
        self.manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        self.records = manifest["splits"][split]
        self.split = split
        if not self.records:
            raise ValueError(f"Empty split: {split}")
        # Check identities without reading validation/test image files.
        for field in ("image_id", "pixel_sha256"):
            groups = [
                [r[field] for r in manifest["splits"][name]]
                for name in ("train", "val", "test")
            ]
            sets = [set(group) for group in groups]
            # The fixed audit may keep identical pixels together in one split.
            # Image IDs must still be unique; pixel overlap across splits is forbidden.
            if field == "image_id" and any(
                len(group) != len(unique) for group, unique in zip(groups, sets)
            ):
                raise ValueError(f"Duplicate {field} within a split")
            if any(sets[a] & sets[b] for a, b in ((0, 1), (0, 2), (1, 2))):
                raise ValueError(f"Cross-split overlap: {field}")

        self.raw_dataset = NEUDataset()
        self.index_by_id = {}
        for index, annotation in enumerate(self.raw_dataset.annotation_files):
            root = ET.parse(annotation).getroot()
            filename = root.findtext("filename")
            image_id = Path(filename.replace("\\", "/")).stem if filename else annotation.stem
            if image_id in self.index_by_id:
                raise ValueError(f"Repeated XML image ID: {image_id}")
            self.index_by_id[image_id] = index
        annotation_digest = hashlib.sha256()
        for record in self.records:
            image_id = record["image_id"]
            if image_id not in self.index_by_id:
                raise ValueError(f"Missing XML: {image_id}")
            path = self.raw_dataset.annotation_files[self.index_by_id[image_id]]
            annotation_digest.update(image_id.encode("utf-8") + b"\0")
            annotation_digest.update(hashlib.sha256(path.read_bytes()).digest())
        self.annotations_sha256 = annotation_digest.hexdigest()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import numpy as np
        record = self.records[index]
        sample = self.raw_dataset[self.index_by_id[record["image_id"]]]
        raw = sample["image"]
        digest = hashlib.sha256()
        digest.update(str(raw.shape).encode("utf-8"))
        digest.update(str(raw.dtype).encode("utf-8"))
        digest.update(raw.tobytes())
        if digest.hexdigest() != record["pixel_sha256"]:
            raise ValueError(f"Image changed: {record['image_id']}")
        if sorted(set(sample["labels"])) != record["labels"]:
            raise ValueError(f"Labels changed: {record['image_id']}")
        if raw.dtype != np.uint8:
            raise ValueError("Expected uint8 image")
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255
        boxes = torch.tensor(sample["boxes"], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(
            [NEU_CLASSES.index(label) + 1 for label in sample["labels"]],
            dtype=torch.int64,
        )
        height, width = raw.shape[:2]
        if not (
            torch.isfinite(boxes).all()
            and (boxes[:, :2] >= 0).all()
            and (boxes[:, 2] <= width).all()
            and (boxes[:, 3] <= height).all()
            and (boxes[:, 2:] > boxes[:, :2]).all()
        ):
            raise ValueError("Invalid detection boxes")
        return image, {
            "boxes": boxes, "labels": labels,
            "image_id": torch.tensor(index, dtype=torch.int64),
            "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
            "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
        }


def neu_detection_collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_neu_detection_loader(split="train", batch_size=2):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    return DataLoader(
        NEUDetectionDataset(split), batch_size=batch_size,
        shuffle=(split == "train"), num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(), drop_last=False,
        collate_fn=neu_detection_collate,
        generator=torch.Generator().manual_seed(SEED),
    )


def check_neu_detection_loader():
    from datetime import datetime, timezone
    from config import OUTPUT_DIR
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    loader = build_neu_detection_loader("train", batch_size=2)
    dataset = loader.dataset
    counts = {name: 0 for name in NEU_CLASSES}
    preview_indices = []
    covered = set()
    for index in range(len(dataset)):
        image, target = dataset[index]
        if image.dtype != torch.float32 or not torch.isfinite(image).all():
            raise RuntimeError("Invalid image tensor")
        if not (0 <= image.min() and image.max() <= 1):
            raise RuntimeError("Invalid image range")
        labels = target["labels"]
        if labels.dtype != torch.int64 or not ((labels >= 1) & (labels <= 6)).all():
            raise RuntimeError("Invalid detection labels")
        if len(labels) != len(target["boxes"]):
            raise RuntimeError("Box/label length mismatch")
        present = set(labels.tolist())
        if present - covered:
            preview_indices.append(index)
            covered.update(present)
        for label in labels.tolist():
            counts[NEU_CLASSES[label - 1]] += 1
    if covered != set(range(1, 7)):
        raise RuntimeError("Training split does not contain all six classes")
    images, targets = next(iter(loader))
    if not isinstance(images, list) or not isinstance(targets, list):
        raise RuntimeError("Detection collation failed")

    output = OUTPUT_DIR / (
        f"neu_detection_loader_check_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}"
    )
    output.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    colours = ["red", "lime", "cyan", "yellow", "magenta", "orange"]
    for axis in axes.flat:
        axis.axis("off")
    for axis, index in zip(axes.flat, preview_indices):
        image, target = dataset[index]
        axis.imshow(image.permute(1, 2, 0).numpy())
        axis.set_title(dataset.records[index]["image_id"])
        for box, label in zip(target["boxes"].tolist(), target["labels"].tolist()):
            x1, y1, x2, y2 = box
            axis.add_patch(Rectangle((x1, y1), x2-x1, y2-y1,
                                    fill=False, edgecolor=colours[label-1], linewidth=1.5))
            axis.text(x1, y1, NEU_CLASSES[label-1], fontsize=7,
                      color=colours[label-1], backgroundcolor="black")
    fig.suptitle("NEU detection — training images, preserved XML coordinates")
    fig.tight_layout()
    fig.savefig(output / "training_boxes.png", dpi=150)
    plt.close(fig)
    report = {
        "split": "train", "images": len(dataset),
        "boxes_per_class": counts, "manifest_sha256": dataset.manifest_sha256,
        "training_annotations_sha256": dataset.annotations_sha256,
        "class_to_detection_id": {name: i+1 for i, name in enumerate(NEU_CLASSES)},
        "box_policy": "XML xyxy coordinates preserved; no one-based conversion",
        "preprocessing": "RGB float32 /255; original resolution; no augmentation",
        "validation_test_images_loaded": False,
    }
    (output / "check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Training samples:", len(dataset))
    print("Training batches:", len(loader))
    print("Image shapes:", [list(image.shape) for image in images])
    print("Target box shapes:", [list(target["boxes"].shape) for target in targets])
    print("Boxes per class:", counts)
    print("All training images and boxes checked.")
    print("Detection labels: 1-6; background reserved as 0.")
    print("NEU detection loader: PASS")
    print("Preview saved:", output / "training_boxes.png")
    print("Validation and test images were not loaded.")
