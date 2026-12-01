"""Severstal images, RLE mask decoding and multi-label targets.

Implementation pending.
"""

"""Read and audit Severstal training images and RLE annotations."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone

import cv2
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from config import PROJECT_ROOT, OUTPUT_DIR


SEVERSTAL_ROOT = PROJECT_ROOT / "data" / "raw" / "severstal"
IMAGE_DIR = SEVERSTAL_ROOT / "train_images"
CSV_PATH = SEVERSTAL_ROOT / "train.csv"

HEIGHT = 256
WIDTH = 1600
CLASS_IDS = (1, 2, 3, 4)


def decode_rle(encoded, height=HEIGHT, width=WIDTH):
    """Decode one-based, column-major run-length encoding."""
    mask = np.zeros(height * width, dtype=np.uint8)
    text = encoded.strip()

    if not text:
        return mask.reshape((height, width), order="F")

    tokens = text.split()
    if len(tokens) % 2:
        raise ValueError("RLE must contain start/length pairs.")

    values = np.array([int(token) for token in tokens], dtype=np.int64)
    starts = values[0::2] - 1
    lengths = values[1::2]
    ends = starts + lengths

    if np.any(starts < 0) or np.any(lengths <= 0):
        raise ValueError("RLE starts and lengths must be positive.")

    if np.any(ends > mask.size):
        raise ValueError("RLE extends outside the image.")

    if np.any(starts[1:] < ends[:-1]):
        raise ValueError("RLE runs overlap or are not sorted.")

    for start, end in zip(starts, ends):
        mask[start:end] = 1

    return mask.reshape((height, width), order="F")


def check_rle_decoder():
    # On a 3x4 image, positions 1 and 2 are in the first column;
    # position 5 is row 2, column 2.
    actual = decode_rle("1 2 5 1", height=3, width=4)
    expected = np.zeros((3, 4), dtype=np.uint8)
    expected[0, 0] = 1
    expected[1, 0] = 1
    expected[1, 1] = 1

    assert np.array_equal(actual, expected)
    assert not decode_rle("", height=3, width=4).any()

    for invalid in ("0 1", "12 2", "1 3 2 1", "1"):
        try:
            decode_rle(invalid, height=3, width=4)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid RLE accepted: {invalid}")

    print("RLE decoder checks passed.")


def pixel_hash(array):
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


class SeverstalDataset:
    """Raw reader: returns a BGR image and four binary mask channels."""

    def __init__(self):
        if not IMAGE_DIR.is_dir() or not CSV_PATH.is_file():
            raise FileNotFoundError(
                "Expected train_images and train.csv in data/raw/severstal."
            )

        self.image_paths = sorted(
            path for path in IMAGE_DIR.iterdir()
            if path.is_file() and path.suffix.lower() == ".jpg"
        )
        if not self.image_paths:
            raise ValueError("No training JPG images found.")

        self.annotations = {}
        image_names = {path.name for path in self.image_paths}
        seen = set()
        self.csv_rows = 0

        with CSV_PATH.open(
            newline="", encoding="utf-8-sig"
        ) as file:
            reader = csv.DictReader(file)
            required = {"ImageId", "ClassId", "EncodedPixels"}

            if not required.issubset(reader.fieldnames or []):
                raise ValueError(
                    f"Unexpected CSV columns: {reader.fieldnames}"
                )

            for row in reader:
                image_id = row["ImageId"].strip()
                class_id = int(row["ClassId"])
                encoded = row["EncodedPixels"]

                if image_id not in image_names:
                    raise ValueError(f"CSV image missing: {image_id}")

                if class_id not in CLASS_IDS:
                    raise ValueError(f"Unknown class ID: {class_id}")

                key = (image_id, class_id)
                if key in seen:
                    raise ValueError(f"Duplicate CSV image/class pair: {key}")

                if encoded is None:
                    raise ValueError(f"Malformed CSV row: {key}")

                seen.add(key)
                self.annotations.setdefault(image_id, {})[class_id] = (
                    encoded.strip()
                )
                self.csv_rows += 1

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError(f"Unreadable image: {image_path}")

        if image.shape[:2] != (HEIGHT, WIDTH):
            raise ValueError(
                f"Unexpected dimensions: {image_path.name}: {image.shape}"
            )

        annotations = self.annotations.get(image_path.name, {})

        try:
            masks = np.stack([
                decode_rle(annotations.get(class_id, ""))
                for class_id in CLASS_IDS
            ])
        except ValueError as error:
            raise ValueError(
                f"Invalid annotation for {image_path.name}: {error}"
            ) from error

        return {
            "image_id": image_path.name,
            "image": image,
            "masks": masks,
            "labels": [
                class_id
                for channel, class_id in enumerate(CLASS_IDS)
                if masks[channel].any()
            ],
        }


def save_preview(dataset, selected, output_path):
    colors = np.array([
        [255, 70, 70],
        [60, 220, 90],
        [70, 130, 255],
        [255, 200, 40],
    ], dtype=np.float64)

    fig, axes = plt.subplots(
        len(selected), 2,
        figsize=(16, 2.5 * len(selected)),
        squeeze=False,
    )

    for row, (label, index) in enumerate(selected.items()):
        sample = dataset[index]
        rgb = cv2.cvtColor(sample["image"], cv2.COLOR_BGR2RGB)
        overlay = rgb.copy()

        for channel, color in enumerate(colors):
            marked = sample["masks"][channel].astype(bool)
            overlay[marked] = (
                0.55 * overlay[marked] + 0.45 * color
            ).astype(np.uint8)

        axes[row, 0].imshow(rgb)
        axes[row, 1].imshow(overlay)
        axes[row, 0].set_title(
            f"{sample['image_id']} — {label}"
        )
        axes[row, 1].set_title(
            f"Annotation overlay | class IDs: {sample['labels']}"
        )

        for axis in axes[row]:
            axis.axis("off")

    fig.suptitle(
        "Severstal ground truth: 1 red / 2 green / 3 blue / 4 yellow"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    check_rle_decoder()
    dataset = SeverstalDataset()

    class_counts = Counter({class_id: 0 for class_id in CLASS_IDS})
    combinations = Counter()
    records = []
    hash_groups = defaultdict(list)
    selected = {}
    overlapping_images = 0

    for index in range(len(dataset)):
        sample = dataset[index]
        masks = sample["masks"]
        labels = sample["labels"]

        class_counts.update(labels)
        combination = "+".join(map(str, labels)) if labels else "none"
        combinations[combination] += 1

        if np.any(masks.sum(axis=0) > 1):
            overlapping_images += 1

        if not labels:
            selected.setdefault("No annotated defect", index)

        for class_id in labels:
            selected.setdefault(f"Class {class_id} example", index)

        image_digest = pixel_hash(sample["image"])
        record = {
            "image_id": sample["image_id"],
            "labels": labels,
            "height": HEIGHT,
            "width": WIDTH,
            "class_pixel_counts": {
                str(class_id): int(masks[channel].sum())
                for channel, class_id in enumerate(CLASS_IDS)
            },
            "image_sha256": image_digest,
            "masks_sha256": pixel_hash(masks),
        }

        records.append(record)
        hash_groups[image_digest].append(record)

        if (index + 1) % 1000 == 0:
            print(
                f"Checked {index + 1}/{len(dataset)} images",
                flush=True,
            )

    duplicates = [
        group for group in hash_groups.values()
        if len(group) > 1
    ]
    conflicts = [
        group for group in duplicates
        if len({record["masks_sha256"] for record in group}) > 1
    ]

    now = datetime.now(timezone.utc)
    output_dir = (
        OUTPUT_DIR
        / f"severstal_audit_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "dataset": "Severstal",
        "created_at_utc": now.isoformat(),
        "csv_sha256": hashlib.sha256(CSV_PATH.read_bytes()).hexdigest(),
        "total_images": len(dataset),
        "csv_rows": dataset.csv_rows,
        "images_with_annotations": sum(bool(r["labels"]) for r in records),
        "images_without_annotated_defects": combinations["none"],
        "multi_label_images": sum(len(r["labels"]) > 1 for r in records),
        "images_containing_each_class": dict(class_counts),
        "label_combinations": dict(combinations),
        "images_with_cross_class_mask_overlap": overlapping_images,
        "exact_duplicate_groups": [
            [record["image_id"] for record in group]
            for group in duplicates
        ],
        "conflicting_duplicate_masks": [
            [record["image_id"] for record in group]
            for group in conflicts
        ],
        "records": records,
        "note": (
            "Missing image/class CSV entries are treated as empty masks. "
            "Four independent mask channels preserve any class overlap. "
            "Only the annotated competition training pool was audited. "
            "No split creation, training, or test evaluation performed."
        ),
    }

    report_path = output_dir / "audit.json"
    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    preview_path = output_dir / "annotation_preview.png"
    save_preview(dataset, selected, preview_path)

    print(f"\nTotal images: {len(dataset)}")
    print(f"CSV rows: {dataset.csv_rows}")
    print(
        "Images without annotated defects:",
        report["images_without_annotated_defects"],
    )
    print("Multi-label images:", report["multi_label_images"])

    print("\nImages containing each class:")
    for class_id in CLASS_IDS:
        print(f"  Class {class_id}: {class_counts[class_id]}")

    print(f"\nExact duplicate groups: {len(duplicates)}")
    print(f"Conflicting duplicate masks: {len(conflicts)}")
    print(f"Images with cross-class mask overlap: {overlapping_images}")
    print(f"Audit saved: {report_path}")
    print(f"Preview saved: {preview_path}")

    if conflicts:
        print("Resolve conflicting annotations before creating splits.")

    print("No dataset files were modified.")
    print("Competition test images were not loaded.")

def create_severstal_splits():
    """Split the audited training pool, keeping source images intact."""
    audit_path = (
        OUTPUT_DIR
        / "severstal_audit_20261102_050513_726259"
        / "audit.json"
    )
    manifest_path = (
        PROJECT_ROOT / "data" / "splits" / "severstal" / "manifest.json"
    )

    if manifest_path.exists():
        raise FileExistsError(
            f"A split manifest already exists: {manifest_path}\n"
            "Keep the existing split fixed; do not overwrite it."
        )

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    records = sorted(audit["records"], key=lambda row: row["image_id"])

    if audit["conflicting_duplicate_masks"]:
        raise ValueError("Resolve conflicting duplicate masks first.")

    # This audited dataset has no duplicates. Stop rather than risk
    # splitting duplicate images if a different audit is supplied later.
    hashes = [row["image_sha256"] for row in records]
    if len(set(hashes)) != len(hashes):
        raise ValueError(
            "Duplicate images detected. Group-aware splitting is required."
        )

    current_csv_hash = hashlib.sha256(CSV_PATH.read_bytes()).hexdigest()
    if current_csv_hash != audit["csv_sha256"]:
        raise ValueError("train.csv changed since the audit. Audit again.")

    dataset = SeverstalDataset()
    if len(dataset) != len(records):
        raise ValueError("The image count changed since the audit.")

    print("Verifying audited images and masks...")
    for index, record in enumerate(records):
        sample = dataset[index]

        if sample["image_id"] != record["image_id"]:
            raise ValueError("Image ordering or filenames changed.")
        if pixel_hash(sample["image"]) != record["image_sha256"]:
            raise ValueError(f"Image changed: {record['image_id']}")
        if pixel_hash(sample["masks"]) != record["masks_sha256"]:
            raise ValueError(f"Masks changed: {record['image_id']}")

        if (index + 1) % 2000 == 0:
            print(f"  Verified {index + 1}/{len(records)}")

    seed = 42
    rng = np.random.default_rng(seed)
    split_names = ("train", "val", "test")
    fractions = np.array([0.70, 0.15, 0.15])
    total = len(records)

    sizes = np.array([
        int(total * fractions[0]),
        int(total * fractions[1]),
        0,
    ])
    sizes[2] = total - sizes[0] - sizes[1]

    # Four independent defect labels plus a defect-free indicator.
    labels = np.zeros((total, 5), dtype=np.int64)
    for index, record in enumerate(records):
        for class_id in record["labels"]:
            labels[index, int(class_id) - 1] = 1
        labels[index, 4] = int(not record["labels"])

    desired = fractions[:, None] * labels.sum(axis=0)[None, :]
    remaining_capacity = sizes.copy()
    remaining = np.ones(total, dtype=bool)
    assignment = np.full(total, -1, dtype=np.int64)

    # Allocate examples with the rarest remaining label first.
    # Class proportions are approximate; split sizes are exact.
    while remaining.any():
        counts = labels[remaining].sum(axis=0)
        present = np.flatnonzero(counts > 0)
        rarest = int(present[np.argmin(counts[present])])

        candidates = np.flatnonzero(
            remaining & (labels[:, rarest] == 1)
        )
        rng.shuffle(candidates)

        for index in candidates:
            available = np.flatnonzero(remaining_capacity > 0)
            deficits = desired[available, rarest]
            choices = available[
                np.isclose(deficits, deficits.max(), rtol=0, atol=1e-12)
            ]

            # Break ties using remaining capacity, then seeded randomness.
            capacities = remaining_capacity[choices]
            choices = choices[capacities == capacities.max()]
            selected = int(rng.choice(choices))

            assignment[index] = selected
            remaining[index] = False
            remaining_capacity[selected] -= 1
            desired[selected] -= labels[index]

    assert (assignment >= 0).all()
    assert (remaining_capacity == 0).all()

    splits = {
        name: [
            record for index, record in enumerate(records)
            if assignment[index] == split_index
        ]
        for split_index, name in enumerate(split_names)
    }

    # Explicit leakage checks.
    id_sets = [
        {row["image_id"] for row in splits[name]}
        for name in split_names
    ]
    hash_sets = [
        {row["image_sha256"] for row in splits[name]}
        for name in split_names
    ]

    for left, right in ((0, 1), (0, 2), (1, 2)):
        assert id_sets[left].isdisjoint(id_sets[right])
        assert hash_sets[left].isdisjoint(hash_sets[right])

    assert sum(map(len, splits.values())) == total

    summary = {}
    for name, rows in splits.items():
        counts = {
            str(class_id): sum(class_id in row["labels"] for row in rows)
            for class_id in CLASS_IDS
        }
        if not all(counts.values()):
            raise ValueError(f"{name}: a defect class is missing.")

        summary[name] = {
            "images": len(rows),
            "without_annotated_defects": sum(
                not row["labels"] for row in rows
            ),
            "multi_label_images": sum(
                len(row["labels"]) > 1 for row in rows
            ),
            "images_containing_each_class": counts,
        }

    manifest = {
        "dataset": "Severstal",
        "seed": seed,
        "method": "rarest-label-first iterative allocation",
        "source_pool": "train_images",
        "fractions": dict(zip(split_names, fractions.tolist())),
        "csv_sha256": current_csv_hash,
        "audit_sha256": hashlib.sha256(
            audit_path.read_bytes()
        ).hexdigest(),
        "summary": summary,
        "splits": splits,
        "note": (
            "Internal held-out test comes from the annotated training pool. "
            "Competition test_images were not loaded. Any future crops "
            "or patches must inherit their source image's split."
        ),
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print("\nSPLIT SUMMARY")
    for name, details in summary.items():
        print(
            f"\n{name.upper()}: {details['images']} images"
            f" | Without annotated defects: "
            f"{details['without_annotated_defects']}"
            f" | Multi-label: {details['multi_label_images']}"
        )
        for class_id, count in details["images_containing_each_class"].items():
            print(f"  Class {class_id}: {count}")

    print("\nImage-ID overlap: none")
    print("Exact-pixel overlap: none")
    print(f"Manifest saved: {manifest_path}")
    print("No images were moved or modified.")
    print("Competition test images were not loaded.")
    print("No model training or test evaluation was performed.")

import torch
from torch.utils.data import Dataset, DataLoader


SEVERSTAL_MANIFEST = (
    PROJECT_ROOT / "data" / "splits" / "severstal" / "manifest.json"
)


class SeverstalSegmentationDataset(Dataset):
    def __init__(self, split="train", augment=False):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        if augment and split != "train":
            raise ValueError("Augmentation is allowed only for training.")

        manifest = json.loads(
            SEVERSTAL_MANIFEST.read_text(encoding="utf-8")
        )
        self.records = manifest["splits"][split]
        self.augment = augment
        self.raw_dataset = SeverstalDataset()

        self.raw_indices = {
            path.name: index
            for index, path in enumerate(
                sorted(IMAGE_DIR.glob("*.jpg"))
            )
        }

        current_hash = hashlib.sha256(CSV_PATH.read_bytes()).hexdigest()
        if current_hash != manifest["csv_sha256"]:
            raise ValueError("train.csv differs from the split manifest.")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image_id = record["image_id"]

        sample = self.raw_dataset[self.raw_indices[image_id]]
        if sample["image_id"] != image_id:
            raise ValueError("Raw dataset index mismatch.")

        image = sample["image"]
        masks = sample["masks"]  # [4, H, W], independent binary masks

        if pixel_hash(image) != record["image_sha256"]:
            raise ValueError(f"Image changed: {image_id}")
        if pixel_hash(masks) != record["masks_sha256"]:
            raise ValueError(f"Masks changed: {image_id}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Identical geometric transforms for image and masks.
        if self.augment:
            if torch.rand(()).item() < 0.5:
                image = image[:, ::-1, :]
                masks = masks[:, :, ::-1]

            if torch.rand(()).item() < 0.5:
                image = image[::-1, :, :]
                masks = masks[:, ::-1, :]

        image_tensor = torch.from_numpy(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        ).float().div(255.0)

        mask_tensor = torch.from_numpy(
            np.ascontiguousarray(masks)
        ).float()

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_id": image_id,
        }


def build_severstal_loader(
    split="train",
    batch_size=2,
    augment=None,
):
    if augment is None:
        augment = split == "train"

    dataset = SeverstalSegmentationDataset(
        split=split,
        augment=augment,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=torch.Generator().manual_seed(42),
    )


def check_severstal_loader():
    torch.manual_seed(42)

    loader = build_severstal_loader("train")
    batch = next(iter(loader))
    images = batch["image"]
    masks = batch["mask"]

    assert images.shape[1:] == (3, HEIGHT, WIDTH)
    assert masks.shape[1:] == (4, HEIGHT, WIDTH)
    assert images.dtype == torch.float32
    assert masks.dtype == torch.float32
    assert torch.isfinite(images).all()
    assert torch.isfinite(masks).all()
    assert 0 <= images.min().item() <= images.max().item() <= 1
    assert torch.all((masks == 0) | (masks == 1))

    # Explicitly check one negative image and each defect class.
    dataset = loader.dataset
    selections = {}

    for index, record in enumerate(dataset.records):
        if not record["labels"]:
            selections.setdefault("No annotated defects", index)

        for class_id in record["labels"]:
            selections.setdefault(f"Class {class_id}", index)

        if len(selections) == 5:
            break

    assert len(selections) == 5, "Missing a required training example."

    colors = np.array([
        [255, 70, 70],
        [60, 220, 90],
        [70, 130, 255],
        [255, 200, 40],
    ], dtype=np.float32)

    fig, axes = plt.subplots(
        len(selections), 2,
        figsize=(16, 2.5 * len(selections)),
        squeeze=False,
    )

    for row_index, (description, index) in enumerate(selections.items()):
        sample = dataset[index]
        record = dataset.records[index]
        sample_masks = sample["mask"].numpy()

        observed_labels = [
            class_id
            for class_id in CLASS_IDS
            if sample_masks[class_id - 1].any()
        ]
        assert observed_labels == sorted(record["labels"])

        # Flips must preserve each class's annotated pixel count.
        for class_id in CLASS_IDS:
            expected = record["class_pixel_counts"][str(class_id)]
            actual = int(sample_masks[class_id - 1].sum())
            assert actual == expected, (
                f"{sample['image_id']}: Class {class_id} pixel count changed."
            )

        rgb = (
            sample["image"].permute(1, 2, 0).numpy() * 255
        ).round().astype(np.uint8)

        overlay = rgb.astype(np.float32)
        for class_index, color in enumerate(colors):
            selected = sample_masks[class_index].astype(bool)
            overlay[selected] = (
                0.55 * overlay[selected] + 0.45 * color
            )

        axes[row_index, 0].imshow(rgb)
        axes[row_index, 0].set_title(
            f"{sample['image_id']} — {description}"
        )
        axes[row_index, 1].imshow(overlay.astype(np.uint8))
        axes[row_index, 1].set_title(
            f"Transformed masks — classes: {observed_labels or 'none'}"
        )

        for axis in axes[row_index]:
            axis.axis("off")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = OUTPUT_DIR / f"severstal_loader_check_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    preview_path = output_dir / "transformed_preview.png"

    fig.suptitle(
        "Training samples with paired augmentation\n"
        "Class 1: red | Class 2: green | Class 3: blue | Class 4: yellow"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(preview_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Training samples: {len(dataset)}")
    print(f"Training batches: {len(loader)}")
    print(f"Image batch shape: {images.shape}")
    print(f"Mask batch shape: {masks.shape}")
    print(f"Image dtype: {images.dtype}")
    print(f"Mask dtype: {masks.dtype}")
    print("All four classes and a defect-free sample checked.")
    print("Per-class pixel counts preserved after augmentation.")
    print("Segmentation batch checks passed.")
    print(f"Preview saved: {preview_path}")
    print("Validation and test samples were not loaded.")


class SeverstalClassificationDataset(Dataset):
    """Four-label classification using the existing fixed splits."""

    HEIGHT = 128
    WIDTH = 800

    def __init__(self, split="train", augment=False):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        if augment and split != "train":
            raise ValueError("Augmentation is allowed only for training.")

        manifest = json.loads(
            SEVERSTAL_MANIFEST.read_text(encoding="utf-8")
        )

        current_csv_hash = hashlib.sha256(
            CSV_PATH.read_bytes()
        ).hexdigest()
        if current_csv_hash != manifest["csv_sha256"]:
            raise ValueError("train.csv changed since the split was created.")

        self.records = manifest["splits"][split]
        self.augment = augment

        self.mean = torch.tensor(
            [0.485, 0.456, 0.406], dtype=torch.float32
        ).view(3, 1, 1)

        self.std = torch.tensor(
            [0.229, 0.224, 0.225], dtype=torch.float32
        ).view(3, 1, 1)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        path = IMAGE_DIR / record["image_id"]

        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"Cannot decode: {path}")

        if pixel_hash(bgr) != record["image_sha256"]:
            raise ValueError(f"Image changed: {record['image_id']}")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(
            rgb,
            (self.WIDTH, self.HEIGHT),
            interpolation=cv2.INTER_AREA,
        )

        # Whole-image flips preserve image-level labels.
        if self.augment:
            if torch.rand(()).item() < 0.5:
                rgb = rgb[:, ::-1, :]
            if torch.rand(()).item() < 0.5:
                rgb = rgb[::-1, :, :]

        image = torch.from_numpy(
            np.ascontiguousarray(rgb.transpose(2, 0, 1))
        ).float().div(255.0)

        image = (image - self.mean) / self.std

        target = torch.zeros(4, dtype=torch.float32)
        for class_id in record["labels"]:
            if class_id not in (1, 2, 3, 4):
                raise ValueError(f"Invalid class ID: {class_id}")
            target[class_id - 1] = 1.0

        return {
            "image": image,
            "target": target,
            "image_id": record["image_id"],
        }


def build_severstal_classification_loader(
    split="train",
    batch_size=8,
    augment=None,
):
    if augment is None:
        augment = split == "train"

    dataset = SeverstalClassificationDataset(
        split=split,
        augment=augment,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=torch.Generator().manual_seed(42),
    )


def check_severstal_classification_loader():
    torch.manual_seed(42)

    loader = build_severstal_classification_loader()
    batch = next(iter(loader))
    images = batch["image"]
    targets = batch["target"]

    assert images.shape == (8, 3, 128, 800)
    assert targets.shape == (8, 4)
    assert images.dtype == torch.float32
    assert targets.dtype == torch.float32
    assert torch.isfinite(images).all()
    assert torch.all((targets == 0) | (targets == 1))

    dataset = loader.dataset
    selections = {}

    for index, record in enumerate(dataset.records):
        labels = record["labels"]

        if not labels:
            selections.setdefault("No annotated defects", index)

        for class_id in labels:
            selections.setdefault(f"Class {class_id}", index)

        if len(labels) > 1:
            selections.setdefault("Multiple classes", index)

        if len(selections) == 6:
            break

    assert len(selections) == 6, "Required sample types were not found."

    fig, axes = plt.subplots(
        len(selections), 1,
        figsize=(14, 2.5 * len(selections)),
        squeeze=False,
    )

    checked_samples = []

    for row, (description, index) in enumerate(selections.items()):
        sample = dataset[index]
        record = dataset.records[index]

        observed = (
            torch.nonzero(sample["target"], as_tuple=False)
            .flatten()
            .add(1)
            .tolist()
        )
        assert observed == sorted(record["labels"])

        # Undo normalization only for display.
        display = (
            sample["image"] * dataset.std + dataset.mean
        ).clamp(0, 1)

        axis = axes[row, 0]
        axis.imshow(display.permute(1, 2, 0).numpy())
        axis.set_title(
            f"{description} | {sample['image_id']} | "
            f"Target: {sample['target'].int().tolist()}"
        )
        axis.axis("off")

        checked_samples.append({
            "description": description,
            "image_id": sample["image_id"],
            "target": sample["target"].tolist(),
        })

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = (
        OUTPUT_DIR / f"severstal_classifier_loader_check_{timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    preview_path = output_dir / "classification_preview.png"
    fig.tight_layout()
    fig.savefig(preview_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    report = {
        "training_samples": len(dataset),
        "training_batches": len(loader),
        "image_batch_shape": list(images.shape),
        "target_batch_shape": list(targets.shape),
        "class_order": [1, 2, 3, 4],
        "checked_samples": checked_samples,
        "preprocessing": {
            "height": dataset.HEIGHT,
            "width": dataset.WIDTH,
            "resize": "INTER_AREA",
            "normalization_mean": [0.485, 0.456, 0.406],
            "normalization_std": [0.229, 0.224, 0.225],
            "training_augmentation": [
                "horizontal flip",
                "vertical flip",
            ],
        },
        "manifest_sha256": hashlib.sha256(
            SEVERSTAL_MANIFEST.read_bytes()
        ).hexdigest(),
        "validation_loaded": False,
        "test_loaded": False,
    }

    (output_dir / "check.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"Training samples: {len(dataset)}")
    print(f"Training batches: {len(loader)}")
    print(f"Image batch shape: {images.shape}")
    print(f"Target batch shape: {targets.shape}")
    print(f"Image dtype: {images.dtype}")
    print(f"Target dtype: {targets.dtype}")
    print("Class order: [1, 2, 3, 4]")
    print("All four classes, a negative and a multi-label sample checked.")
    print("Classification loader checks passed.")
    print(f"Preview saved: {preview_path}")
    print("Validation and test samples were not loaded.")

if __name__ == "__main__":
    main()