"""KolektorSDD2 official splits and binary masks.

Implementation pending.
"""

"""Audit KolektorSDD2 image/mask pairs without modifying the dataset."""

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

import torch
from torch.utils.data import Dataset, DataLoader

DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "kolektor_sdd2"


def pixel_hash(array):
    """Hash decoded pixels, including their shape and data type."""
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def read_pair(image_path, mask_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

    if image is None:
        raise ValueError(f"Unreadable image: {image_path}")

    if mask is None:
        raise ValueError(f"Unreadable mask: {mask_path}")

    # Accept identical RGB mask channels, but reject coloured masks.
    if mask.ndim == 3:
        if mask.shape[2] != 3:
            raise ValueError(f"Unexpected mask channels: {mask_path}")
        if not (
            np.array_equal(mask[:, :, 0], mask[:, :, 1])
            and np.array_equal(mask[:, :, 0], mask[:, :, 2])
        ):
            raise ValueError(f"Mask channels differ: {mask_path}")
        mask = mask[:, :, 0]

    if mask.ndim != 2:
        raise ValueError(f"Mask must be two-dimensional: {mask_path}")

    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"Image/mask dimensions differ: {image_path.name}"
        )

    values = np.unique(mask)
    if not set(values.tolist()).issubset({0, 1, 255}):
        raise ValueError(
            f"Unexpected mask values {values.tolist()}: {mask_path}"
        )

    binary_mask = (mask > 0).astype(np.uint8)
    return image, binary_mask, values.tolist()


def audit_split(split):
    folder = DATA_ROOT / split

    if not folder.is_dir():
        raise FileNotFoundError(f"Missing folder: {folder}")

    png_files = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() == ".png"
    )

    images = [
        path for path in png_files
        if not path.stem.lower().endswith("_gt")
    ]
    masks = {
        path.name for path in png_files
        if path.stem.lower().endswith("_gt")
    }

    if not images:
        raise ValueError(f"No images found in {folder}")

    expected_masks = {
        f"{image.stem}_GT.png" for image in images
    }

    missing = expected_masks - masks
    orphaned = masks - expected_masks

    if missing or orphaned:
        raise ValueError(
            f"{split}: missing masks={sorted(missing)[:10]}, "
            f"orphan masks={sorted(orphaned)[:10]}"
        )

    records = []
    dimensions = Counter()
    observed_values = set()

    for index, image_path in enumerate(images, start=1):
        mask_path = folder / f"{image_path.stem}_GT.png"
        image, mask, values = read_pair(image_path, mask_path)

        height, width = mask.shape
        defect_pixels = int(mask.sum())

        dimensions[f"{width}x{height}"] += 1
        observed_values.update(values)

        records.append({
            "image_id": image_path.stem,
            "official_split": split,
            "image": image_path.relative_to(DATA_ROOT).as_posix(),
            "mask": mask_path.relative_to(DATA_ROOT).as_posix(),
            "width": width,
            "height": height,
            "has_defect": defect_pixels > 0,
            "defect_pixels": defect_pixels,
            "defect_fraction": defect_pixels / mask.size,
            "image_sha256": pixel_hash(image),
            "mask_sha256": pixel_hash(mask),
        })

        if index % 500 == 0:
            print(
                f"  {split}: checked {index}/{len(images)}",
                flush=True,
            )

    positives = sum(record["has_defect"] for record in records)

    summary = {
        "images": len(records),
        "defective": positives,
        "defect_free": len(records) - positives,
        "dimensions_width_x_height": dict(dimensions),
        "observed_mask_values": sorted(observed_values),
    }

    return records, summary


def save_preview(records, output_path):
    # Preview official training data only.
    positive = [
        record for record in records
        if record["official_split"] == "train"
        and record["has_defect"]
    ][:3]

    negative = [
        record for record in records
        if record["official_split"] == "train"
        and not record["has_defect"]
    ][:1]

    examples = positive + negative

    if not examples:
        raise ValueError("No training examples available for preview.")

    fig, axes = plt.subplots(
        len(examples),
        3,
        figsize=(9, 3.5 * len(examples)),
        squeeze=False,
    )

    for row, record in enumerate(examples):
        image, mask, _ = read_pair(
            DATA_ROOT / record["image"],
            DATA_ROOT / record["mask"],
        )
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        overlay = rgb.copy()
        selected = mask.astype(bool)

        overlay[selected] = (
            0.55 * rgb[selected]
            + 0.45 * np.array([255, 0, 0])
        ).astype(np.uint8)

        axes[row, 0].imshow(rgb)
        axes[row, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[row, 2].imshow(overlay)

        status = "defective" if record["has_defect"] else "defect-free"
        axes[row, 0].set_title(f"{record['image_id']} — {status}")
        axes[row, 1].set_title("Ground-truth mask")
        axes[row, 2].set_title("Mask overlay")

        for axis in axes[row]:
            axis.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

def create_split_manifest(records):
    """Create fixed splits without moving or copying dataset files."""
    seed = 42
    validation_fraction = 0.20

    # Refuse this simple stratified split if exact duplicates exist.
    # Duplicate groups would need to be assigned together.
    hashes = [record["image_sha256"] for record in records]
    if len(hashes) != len(set(hashes)):
        raise ValueError(
            "Exact duplicate images found. Group-aware splitting "
            "is required before creating the manifest."
        )

    official_train = [
        record for record in records
        if record["official_split"] == "train"
    ]
    test = [
        record for record in records
        if record["official_split"] == "test"
    ]

    rng = np.random.default_rng(seed)
    train = []
    validation = []

    for has_defect in (False, True):
        group = sorted(
            [
                record for record in official_train
                if record["has_defect"] == has_defect
            ],
            key=lambda record: record["image"],
        )

        if len(group) < 2:
            raise ValueError(
                "Each training stratum needs at least two images."
            )

        order = rng.permutation(len(group))
        validation_count = round(len(group) * validation_fraction)

        validation.extend(
            group[int(index)]
            for index in order[:validation_count]
        )
        train.extend(
            group[int(index)]
            for index in order[validation_count:]
        )

    splits = {
        "train": sorted(train, key=lambda record: record["image"]),
        "val": sorted(validation, key=lambda record: record["image"]),
        "test": sorted(test, key=lambda record: record["image"]),
    }

    all_paths = [
        record["image"]
        for split_records in splits.values()
        for record in split_records
    ]

    if len(all_paths) != len(set(all_paths)):
        raise ValueError("An image appears in multiple splits.")

    if set(all_paths) != {record["image"] for record in records}:
        raise ValueError("Split coverage does not match the dataset.")

    for first, second in (
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ):
        first_hashes = {
            record["image_sha256"] for record in splits[first]
        }
        second_hashes = {
            record["image_sha256"] for record in splits[second]
        }

        if first_hashes & second_hashes:
            raise ValueError(
                f"Exact-pixel overlap between {first} and {second}."
            )

    manifest = {
        "dataset": "KolektorSDD2",
        "seed": seed,
        "validation_fraction_of_official_train": validation_fraction,
        "strategy": "Stratified by presence of annotated defect",
        "official_test_preserved": True,
        "path_base": "data/raw/kolektor_sdd2",
        "mask_encoding": {
            "background": 0,
            "defect": 255,
            "training_conversion": "mask > 0",
        },
        "splits": splits,
    }

    destination = (
        PROJECT_ROOT
        / "data"
        / "splits"
        / "kolektor_sdd2"
        / "manifest.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        existing = json.loads(
            destination.read_text(encoding="utf-8")
        )
        if existing != manifest:
            raise RuntimeError(
                "A different split manifest already exists. "
                "It was not overwritten. Investigate the difference."
            )
        print("\nExisting manifest matches; no changes made.")
    else:
        with destination.open("x", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)

    print("\nSPLIT SUMMARY")

    for name, split_records in splits.items():
        defective = sum(
            record["has_defect"] for record in split_records
        )
        print(
            f"{name.upper():5s}: {len(split_records)} images | "
            f"Defective: {defective} | "
            f"Defect-free: {len(split_records) - defective}"
        )

    print("Image-path overlap: none")
    print("Exact-pixel overlap: none")
    print("Official test split: preserved")
    print(f"Manifest saved: {destination}")

SEG_HEIGHT = 640
SEG_WIDTH = 256
SEG_BATCH_SIZE = 4

KSDD2_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "splits"
    / "kolektor_sdd2"
    / "manifest.json"
)


class KolektorSegmentationDataset(Dataset):
    def __init__(self, split="train", augment=False):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")

        if augment and split != "train":
            raise ValueError("Augmentation is only allowed for training.")

        if not KSDD2_MANIFEST.is_file():
            raise FileNotFoundError(
                f"Create the split manifest first: {KSDD2_MANIFEST}"
            )

        manifest = json.loads(
            KSDD2_MANIFEST.read_text(encoding="utf-8")
        )

        if manifest["dataset"] != "KolektorSDD2":
            raise ValueError("Wrong dataset manifest.")

        self.records = manifest["splits"][split]
        self.augment = augment

        if not self.records:
            raise ValueError(f"The {split} split is empty.")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        image, mask, _ = read_pair(
            DATA_ROOT / record["image"],
            DATA_ROOT / record["mask"],
        )

        # Detect changed dataset files after the audit.
        if pixel_hash(image) != record["image_sha256"]:
            raise ValueError(f"Image changed: {record['image']}")

        if pixel_hash(mask) != record["mask_sha256"]:
            raise ValueError(f"Mask changed: {record['mask']}")

        original_has_defect = bool(mask.any())

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = cv2.resize(
            image,
            (SEG_WIDTH, SEG_HEIGHT),
            interpolation=cv2.INTER_LINEAR,
        )
        mask = cv2.resize(
            mask,
            (SEG_WIDTH, SEG_HEIGHT),
            interpolation=cv2.INTER_NEAREST,
        )

        # Stop if resizing completely removes an annotated defect.
        if original_has_defect and not mask.any():
            raise ValueError(
                "Defect vanished during resizing: "
                f"{record['image']}. Review the target resolution."
            )

        # Apply identical geometric transformations to image and mask.
        if self.augment:
            if torch.rand(()).item() < 0.5:
                image = np.flip(image, axis=1)
                mask = np.flip(mask, axis=1)

            if torch.rand(()).item() < 0.5:
                image = np.flip(image, axis=0)
                mask = np.flip(mask, axis=0)

        # Copies remove negative strides introduced by flipping.
        image_tensor = torch.from_numpy(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        ).float() / 255.0

        mask_tensor = torch.from_numpy(
            np.ascontiguousarray(mask[None, :, :])
        ).float()

        return image_tensor, mask_tensor


def build_segmentation_loader(
    split="train",
    augment=None,
    balanced=False,
):
    from torch.utils.data import WeightedRandomSampler

    if balanced and split != "train":
        raise ValueError(
            "Balanced sampling is only allowed for training."
        )

    if augment is None:
        augment = split == "train"

    dataset = KolektorSegmentationDataset(
        split=split,
        augment=augment,
    )

    generator = torch.Generator().manual_seed(42)
    sampler = None

    if balanced:
        positive_count = sum(
            record["has_defect"] for record in dataset.records
        )
        negative_count = len(dataset) - positive_count

        if positive_count == 0 or negative_count == 0:
            raise ValueError(
                "Balanced sampling requires both image categories."
            )

        # Each category receives equal total sampling weight.
        weights = [
            1.0 / positive_count
            if record["has_defect"]
            else 1.0 / negative_count
            for record in dataset.records
        ]

        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(dataset),
            replacement=True,
            generator=torch.Generator().manual_seed(42),
        )

    return DataLoader(
        dataset,
        batch_size=SEG_BATCH_SIZE,
        shuffle=(split == "train" and sampler is None),
        sampler=sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )


def check_segmentation_loader():
    torch.manual_seed(42)

    loader = build_segmentation_loader("train")
    images, masks = next(iter(loader))

    assert images.shape == (
        SEG_BATCH_SIZE, 3, SEG_HEIGHT, SEG_WIDTH
    )
    assert masks.shape == (
        SEG_BATCH_SIZE, 1, SEG_HEIGHT, SEG_WIDTH
    )
    assert images.dtype == torch.float32
    assert masks.dtype == torch.float32
    assert torch.isfinite(images).all()
    assert torch.isfinite(masks).all()
    assert ((images >= 0) & (images <= 1)).all()
    assert ((masks == 0) | (masks == 1)).all()

    print("\nSEGMENTATION BATCH")
    print(f"Training samples: {len(loader.dataset)}")
    print(f"Training batches: {len(loader)}")
    print(f"Image batch shape: {images.shape}")
    print(f"Mask batch shape: {masks.shape}")
    print(f"Image dtype: {images.dtype}")
    print(f"Mask dtype: {masks.dtype}")
    print(f"Mask values in this batch: {torch.unique(masks).tolist()}")

    # Explicitly test a positive and negative sample.
    # A randomly sampled batch may contain only defect-free images.
    dataset = loader.dataset
    example_indices = [
        next(
            index for index, record in enumerate(dataset.records)
            if record["has_defect"] == has_defect
        )
        for has_defect in (True, False)
    ]

    fig, axes = plt.subplots(2, 3, figsize=(9, 9))

    for row, index in enumerate(example_indices):
        image, mask = dataset[index]
        record = dataset.records[index]

        rgb = image.permute(1, 2, 0).numpy()
        binary = mask[0].numpy().astype(bool)

        assert bool(binary.any()) == record["has_defect"]

        overlay = rgb.copy()
        overlay[binary] = (
            0.55 * rgb[binary]
            + 0.45 * np.array([1.0, 0.0, 0.0])
        )

        axes[row, 0].imshow(rgb)
        axes[row, 1].imshow(binary, cmap="gray", vmin=0, vmax=1)
        axes[row, 2].imshow(overlay)

        axes[row, 0].set_title(record["image_id"])
        axes[row, 1].set_title("Transformed mask")
        axes[row, 2].set_title("Transformed overlay")

        for axis in axes[row]:
            axis.axis("off")

    now = datetime.now(timezone.utc)
    output_dir = (
        OUTPUT_DIR
        / f"kolektor_loader_check_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    preview_path = output_dir / "transformed_preview.png"

    fig.tight_layout()
    fig.savefig(preview_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("Positive and negative sample checks passed.")
    print("Segmentation batch checks passed.")
    print(f"Preview saved: {preview_path}")
    print("Test split was not loaded.")

def main():
    records = []
    summaries = {}

    for split in ("train", "test"):
        split_records, summary = audit_split(split)
        records.extend(split_records)
        summaries[split] = summary

        print(f"\n{split.upper()}")
        print(f"  Image/mask pairs: {summary['images']}")
        print(f"  Defective: {summary['defective']}")
        print(f"  Defect-free: {summary['defect_free']}")
        print(f"  Mask values: {summary['observed_mask_values']}")

    by_hash = defaultdict(list)
    for record in records:
        by_hash[record["image_sha256"]].append(record)

    duplicate_groups = [
        group for group in by_hash.values()
        if len(group) > 1
    ]
    cross_split_groups = [
        group for group in duplicate_groups
        if len({r["official_split"] for r in group}) > 1
    ]
    conflicting_groups = [
        group for group in duplicate_groups
        if len({r["mask_sha256"] for r in group}) > 1
    ]

    def group_members(groups):
        return [
            [record["image"] for record in group]
            for group in groups
        ]

    expected_counts = {
        "train": (2331, 246, 2085),
        "test": (1004, 110, 894),
    }

    counts_match = all(
        (
            summaries[split]["images"],
            summaries[split]["defective"],
            summaries[split]["defect_free"],
        ) == expected
        for split, expected in expected_counts.items()
    )

    now = datetime.now(timezone.utc)
    output_dir = (
        OUTPUT_DIR
        / f"kolektor_sdd2_audit_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "dataset": "KolektorSDD2",
        "created_at_utc": now.isoformat(),
        "root": str(DATA_ROOT.resolve()),
        "splits": summaries,
        "matches_published_counts": counts_match,
        "exact_duplicate_groups": group_members(duplicate_groups),
        "cross_split_duplicate_groups": group_members(cross_split_groups),
        "duplicate_images_with_conflicting_masks": group_members(
            conflicting_groups
        ),
        "records": records,
        "note": (
            "Dataset integrity audit only. No training or test "
            "performance evaluation. Exact decoded-pixel hashes "
            "do not detect all near-duplicates or shared source items."
        ),
    }

    (output_dir / "audit.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    preview_path = output_dir / "training_mask_preview.png"
    save_preview(records, preview_path)

    print(f"\nPublished counts match: {counts_match}")
    print(f"Exact duplicate groups: {len(duplicate_groups)}")
    print(f"Cross-split duplicate groups: {len(cross_split_groups)}")
    print(f"Conflicting duplicate masks: {len(conflicting_groups)}")
    print(f"Audit saved: {output_dir / 'audit.json'}")
    print(f"Preview saved: {preview_path}")

    if not counts_match or cross_split_groups or conflicting_groups:
        print("Review the audit findings before creating validation splits.")

    print("\nNo dataset files or official splits were modified.")
    print("Test performance was not evaluated.")
    if not counts_match or cross_split_groups or conflicting_groups:
        raise RuntimeError(
            "Resolve the audit findings before creating splits."
        )

    create_split_manifest(records)

if __name__ == "__main__":
    main()

