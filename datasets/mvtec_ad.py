"""MVTec AD normal-only training and category-specific test masks.

Implementation pending.
"""

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json

import cv2
import numpy as np

from config import PROJECT_ROOT, OUTPUT_DIR


MVTEC_ROOT = PROJECT_ROOT / "data" / "raw" / "mvtec_ad"

MVTEC_CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
)


def pixel_hash(array):
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def audit_mvtec():
    if not MVTEC_ROOT.is_dir():
        raise FileNotFoundError(MVTEC_ROOT)

    def relative(path):
        return path.relative_to(MVTEC_ROOT).as_posix()

    records = []
    errors = []
    summary = {}
    image_groups = defaultdict(list)
    mask_values_seen = set()
    normal_previews = []
    checked = 0

    for category in MVTEC_CATEGORIES:
        category_root = MVTEC_ROOT / category
        counts = Counter()
        used_masks = set()

        for required in ("train", "test", "ground_truth"):
            if not (category_root / required).is_dir():
                errors.append({
                    "path": f"{category}/{required}",
                    "error": "Required directory missing",
                })

        for split in ("train", "test"):
            split_root = category_root / split
            if not split_root.is_dir():
                continue

            image_paths = sorted(split_root.rglob("*.png"))
            if not image_paths:
                errors.append({
                    "path": relative(split_root),
                    "error": "No PNG images found",
                })

            for image_path in image_paths:
                checked += 1
                try:
                    parts = image_path.relative_to(split_root).parts
                    if len(parts) != 2:
                        raise ValueError(
                            "Expected split/defect_type/image.png"
                        )

                    defect_type = parts[0]
                    is_anomaly = defect_type != "good"

                    if split == "train" and is_anomaly:
                        raise ValueError(
                            "Anomaly folder found in official training data"
                        )

                    raw = cv2.imread(
                        str(image_path), cv2.IMREAD_UNCHANGED
                    )
                    if raw is None:
                        raise ValueError("Image cannot be decoded")
                    if raw.dtype != np.uint8:
                        raise ValueError("Expected an 8-bit image")

                    if raw.ndim == 2:
                        rgb = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)
                    elif raw.ndim == 3 and raw.shape[2] == 3:
                        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
                    else:
                        raise ValueError(
                            f"Unsupported image shape: {raw.shape}"
                        )

                    height, width = raw.shape[:2]
                    mask_path = None
                    mask_hash = None
                    defect_pixels = 0

                    if is_anomaly:
                        mask_path = (
                            category_root
                            / "ground_truth"
                            / defect_type
                            / f"{image_path.stem}_mask.png"
                        )

                        if not mask_path.is_file():
                            raise ValueError(
                                f"Missing mask: {relative(mask_path)}"
                            )

                        mask = cv2.imread(
                            str(mask_path), cv2.IMREAD_UNCHANGED
                        )
                        if mask is None:
                            raise ValueError("Mask cannot be decoded")
                        if mask.ndim != 2:
                            raise ValueError("Expected a single-channel mask")
                        if mask.shape != (height, width):
                            raise ValueError(
                                f"Mask shape {mask.shape} differs from "
                                f"image shape {(height, width)}"
                            )

                        values = set(np.unique(mask).tolist())
                        mask_values_seen.update(values)

                        if not values.issubset({0, 255}):
                            raise ValueError(
                                f"Unexpected mask values: {sorted(values)}"
                            )

                        binary_mask = (mask > 0).astype(np.uint8)
                        defect_pixels = int(binary_mask.sum())

                        if defect_pixels == 0:
                            raise ValueError("Anomaly has an empty mask")

                        mask_hash = pixel_hash(binary_mask)
                        used_masks.add(mask_path)

                    record = {
                        "image_id": relative(image_path),
                        "category": category,
                        "official_split": split,
                        "defect_type": defect_type,
                        "is_anomaly": is_anomaly,
                        "image": relative(image_path),
                        "mask": relative(mask_path) if mask_path else None,
                        "height": int(height),
                        "width": int(width),
                        "image_sha256": pixel_hash(raw),
                        # Compare grayscale/RGB-equivalent images consistently.
                        "rgb_sha256": pixel_hash(rgb),
                        "mask_sha256": mask_hash,
                        "defect_pixels": defect_pixels,
                    }

                    records.append(record)
                    image_groups[record["rgb_sha256"]].append(record)
                    counts[f"{split}_{'anomaly' if is_anomaly else 'good'}"] += 1

                    # Preview only normal training images.
                    if split == "train" and counts["train_good"] == 1:
                        normal_previews.append((
                            category,
                            cv2.resize(
                                rgb, (256, 256),
                                interpolation=cv2.INTER_AREA,
                            ),
                        ))

                except (ValueError, OSError) as error:
                    errors.append({
                        "path": relative(image_path),
                        "error": str(error),
                    })

                if checked % 500 == 0:
                    print(f"Checked {checked} image files")

        all_masks = set(
            (category_root / "ground_truth").rglob("*.png")
        )
        for mask_path in sorted(all_masks - used_masks):
            errors.append({
                "path": relative(mask_path),
                "error": "Mask is orphaned or its image/mask pair failed checks",
            })

        summary[category] = {
            "train_good": counts["train_good"],
            "test_good": counts["test_good"],
            "test_anomaly": counts["test_anomaly"],
        }

        print(
            f"{category:12s}"
            f" | Train good: {counts['train_good']:4d}"
            f" | Test good: {counts['test_good']:3d}"
            f" | Test anomaly: {counts['test_anomaly']:3d}"
        )

    duplicate_groups = []
    cross_split_groups = []
    conflicting_groups = []

    for image_hash, group in image_groups.items():
        if len(group) < 2:
            continue

        entry = {
            "rgb_sha256": image_hash,
            "images": [row["image"] for row in group],
            "categories": sorted({row["category"] for row in group}),
        }
        duplicate_groups.append(entry)

        if len({row["official_split"] for row in group}) > 1:
            cross_split_groups.append(entry)

        # For normal images, None represents an implicit all-zero mask.
        signatures = {
            (row["is_anomaly"], row["mask_sha256"])
            for row in group
        }
        if len(signatures) > 1:
            conflicting_groups.append(entry)

    totals = {
        "train_good": sum(row["train_good"] for row in summary.values()),
        "test_good": sum(row["test_good"] for row in summary.values()),
        "test_anomaly": sum(
            row["test_anomaly"] for row in summary.values()
        ),
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = OUTPUT_DIR / f"mvtec_audit_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "dataset": "MVTec AD",
        "categories": list(MVTEC_CATEGORIES),
        "summary": summary,
        "totals": totals,
        "validated_images": len(records),
        "mask_values": sorted(mask_values_seen),
        "exact_rgb_duplicate_groups": duplicate_groups,
        "official_train_test_duplicate_groups": cross_split_groups,
        "conflicting_duplicate_annotations": conflicting_groups,
        "errors": errors,
        "records": records,
        "structural_checks_passed": not errors,
        "note": (
            "Official splits unchanged. Test files and masks were checked "
            "for integrity only. No model predictions or test performance "
            "were computed. Preview contains normal training images only."
        ),
    }

    report_path = output_dir / "audit.json"
    report_path.write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    if normal_previews:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 5, figsize=(15, 9))
        for axis in axes.flat:
            axis.axis("off")

        for axis, (category, image) in zip(axes.flat, normal_previews):
            axis.imshow(image)
            axis.set_title(category)

        fig.suptitle("MVTec AD — normal training examples")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        preview_path = output_dir / "normal_training_preview.png"
        fig.savefig(preview_path, dpi=150)
        plt.close(fig)
        print(f"\nPreview saved: {preview_path}")

    print("\nTOTALS")
    for name, count in totals.items():
        print(f"{name}: {count}")

    print(f"Validated images: {len(records)}")
    print(f"Mask values: {sorted(mask_values_seen)}")
    print(f"Exact RGB duplicate groups: {len(duplicate_groups)}")
    print(f"Official train/test duplicate groups: {len(cross_split_groups)}")
    print(f"Conflicting duplicate annotations: {len(conflicting_groups)}")
    print(f"Audit errors: {len(errors)}")

    for error in errors[:20]:
        print("ERROR:", error)

    print(f"Audit saved: {report_path}")
    print("No source files or official splits were modified.")
    print("No training or test performance evaluation was performed.")

def create_mvtec_splits():
    audit_path = (
        OUTPUT_DIR
        / "mvtec_audit_20261102_150247_539015"
        / "audit.json"
    )
    manifest_path = (
        PROJECT_ROOT / "data" / "splits" / "mvtec_ad" / "manifest.json"
    )

    if manifest_path.exists():
        raise FileExistsError(
            f"Manifest already exists: {manifest_path}\n"
            "Keep the existing split fixed."
        )

    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    if not audit["structural_checks_passed"]:
        raise ValueError("The dataset audit did not pass.")

    for field in (
        "errors",
        "exact_rgb_duplicate_groups",
        "official_train_test_duplicate_groups",
        "conflicting_duplicate_annotations",
    ):
        if audit[field]:
            raise ValueError(f"Resolve {field} before splitting.")

    records = sorted(
        audit["records"], key=lambda record: record["image_id"]
    )
    ids = [record["image_id"] for record in records]
    hashes = [record["rgb_sha256"] for record in records]

    if len(set(ids)) != len(ids) or len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate IDs or image pixels remain.")

    # Verify the files that will supply training and validation.
    normal_records = [
        record for record in records
        if record["official_split"] == "train"
    ]

    print("Verifying official training images...")

    for index, record in enumerate(normal_records):
        if record["is_anomaly"] or record["defect_type"] != "good":
            raise ValueError("Unexpected anomaly in the training pool.")
        if record["mask"] is not None:
            raise ValueError("Unexpected mask on a normal training image.")

        path = MVTEC_ROOT / record["image"]
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

        if raw is None:
            raise ValueError(f"Cannot decode: {path}")
        if pixel_hash(raw) != record["image_sha256"]:
            raise ValueError(f"Image changed: {record['image_id']}")

        if (index + 1) % 500 == 0:
            print(f"  Verified {index + 1}/{len(normal_records)}")

    seed = 42
    validation_fraction = 0.20
    splits = {"train": [], "val": [], "test": []}
    summary = {}

    for category_index, category in enumerate(MVTEC_CATEGORIES):
        category_train = [
            record for record in normal_records
            if record["category"] == category
        ]
        category_test = [
            record for record in records
            if record["category"] == category
            and record["official_split"] == "test"
        ]

        if len(category_train) < 2 or not category_test:
            raise ValueError(f"Incomplete category: {category}")

        # Separate deterministic random stream for each category.
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, category_index])
        )
        order = rng.permutation(len(category_train))

        val_count = max(
            1, int(len(category_train) * validation_fraction)
        )
        validation_indices = set(order[:val_count].tolist())

        train_rows = [
            record for index, record in enumerate(category_train)
            if index not in validation_indices
        ]
        val_rows = [
            record for index, record in enumerate(category_train)
            if index in validation_indices
        ]

        splits["train"].extend(train_rows)
        splits["val"].extend(val_rows)
        splits["test"].extend(category_test)

        summary[category] = {
            "train_good": len(train_rows),
            "val_good": len(val_rows),
            "test_good": sum(
                not record["is_anomaly"] for record in category_test
            ),
            "test_anomaly": sum(
                record["is_anomaly"] for record in category_test
            ),
        }

    for rows in splits.values():
        rows.sort(key=lambda record: record["image_id"])

    split_names = ("train", "val", "test")
    id_sets = [
        {record["image_id"] for record in splits[name]}
        for name in split_names
    ]
    hash_sets = [
        {record["rgb_sha256"] for record in splits[name]}
        for name in split_names
    ]

    for left, right in ((0, 1), (0, 2), (1, 2)):
        if not id_sets[left].isdisjoint(id_sets[right]):
            raise RuntimeError("Image-ID overlap detected.")
        if not hash_sets[left].isdisjoint(hash_sets[right]):
            raise RuntimeError("Exact-pixel overlap detected.")

    official_test_ids = {
        record["image_id"] for record in records
        if record["official_split"] == "test"
    }
    official_train_ids = {
        record["image_id"] for record in normal_records
    }

    if id_sets[2] != official_test_ids:
        raise RuntimeError("Official test split changed.")
    if id_sets[0] | id_sets[1] != official_train_ids:
        raise RuntimeError("Training pool was not fully partitioned.")
    if sum(len(rows) for rows in splits.values()) != len(records):
        raise RuntimeError("Record count mismatch.")

    manifest = {
        "dataset": "MVTec AD",
        "seed": seed,
        "validation_fraction": validation_fraction,
        "method": (
            "Per-category seeded random split of official normal "
            "training images; validation count rounded down."
        ),
        "audit_sha256": hashlib.sha256(
            audit_path.read_bytes()
        ).hexdigest(),
        "categories": list(MVTEC_CATEGORIES),
        "summary": summary,
        "splits": splits,
        "official_test_preserved": True,
        "validation_contains_anomalies": False,
        "note": (
            "Train and validation contain only normal images. "
            "Validation cannot measure anomaly recall or binary AUROC. "
            "Official test records are preserved from the integrity audit; "
            "test image files were not decoded by this split operation. "
            "No test performance was evaluated."
        ),
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print("\nPER-CATEGORY SPLITS")
    for category, counts in summary.items():
        print(
            f"{category:12s}"
            f" | Train: {counts['train_good']:3d}"
            f" | Val: {counts['val_good']:3d}"
            f" | Test good: {counts['test_good']:3d}"
            f" | Test anomaly: {counts['test_anomaly']:3d}"
        )

    print("\nTOTALS")
    for name in split_names:
        print(f"{name.upper()}: {len(splits[name])}")

    print("Image-ID overlap: none")
    print("Exact-pixel overlap: none")
    print("Official test split: preserved")
    print("Training and validation: normal images only")
    print(f"Manifest saved: {manifest_path}")
    print("No source files were modified.")
    print("No model training or test evaluation was performed.")

import torch
from torch.utils.data import Dataset, DataLoader


MVTEC_MANIFEST = (
    PROJECT_ROOT / "data" / "splits" / "mvtec_ad" / "manifest.json"
)


class MVTecNormalDataset(Dataset):
    """Normal training/validation images for a reconstruction baseline."""

    def __init__(self, category, split="train", image_size=256):
        if category not in MVTEC_CATEGORIES:
            raise ValueError(f"Unknown category: {category}")
        if split not in ("train", "val"):
            raise ValueError(
                "This loader handles normal train/val images only."
            )
        if image_size <= 0:
            raise ValueError("image_size must be positive.")

        manifest = json.loads(
            MVTEC_MANIFEST.read_text(encoding="utf-8")
        )
        self.records = [
            record for record in manifest["splits"][split]
            if record["category"] == category
        ]
        self.category = category
        self.image_size = image_size

        if not self.records:
            raise ValueError(f"No records for {category}/{split}")

        for record in self.records:
            if (
                record["is_anomaly"]
                or record["defect_type"] != "good"
                or record["official_split"] != "train"
                or record["mask"] is not None
            ):
                raise ValueError("Unexpected record in normal-image loader.")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image_path = MVTEC_ROOT / record["image"]

        raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError(f"Cannot decode: {image_path}")
        if pixel_hash(raw) != record["image_sha256"]:
            raise ValueError(f"Image changed: {record['image_id']}")
        if raw.dtype != np.uint8:
            raise ValueError("Expected an 8-bit image.")

        if raw.ndim == 2:
            rgb = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)
        elif raw.ndim == 3 and raw.shape[2] == 3:
            rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError(f"Unsupported image shape: {raw.shape}")

        # Explicit baseline preprocessing: full image resized to a square.
        # No random augmentation or cropping.
        resized = cv2.resize(
            rgb,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_AREA,
        )

        image = torch.from_numpy(
            np.ascontiguousarray(resized.transpose(2, 0, 1))
        ).float().div(255.0)

        return {
            "image": image,
            "image_id": record["image_id"],
            "category": self.category,
            "original_height_width": torch.tensor(
                [record["height"], record["width"]],
                dtype=torch.int64,
            ),
        }


def build_mvtec_normal_loader(
    category="bottle",
    split="train",
    batch_size=8,
    image_size=256,
):
    dataset = MVTecNormalDataset(
        category=category,
        split=split,
        image_size=image_size,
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


def check_mvtec_loader():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loader = build_mvtec_normal_loader(category="bottle")
    batch = next(iter(loader))
    images = batch["image"]

    assert images.shape == (8, 3, 256, 256)
    assert images.dtype == torch.float32
    assert torch.isfinite(images).all()
    assert images.min().item() >= 0
    assert images.max().item() <= 1

    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    checked_categories = []

    for axis, category in zip(axes.flat, MVTEC_CATEGORIES):
        dataset = MVTecNormalDataset(category, split="train")
        sample = dataset[0]
        image = sample["image"]

        assert image.shape == (3, 256, 256)
        assert image.dtype == torch.float32
        assert torch.isfinite(image).all()
        assert 0 <= image.min().item() <= image.max().item() <= 1

        checked_categories.append(category)
        axis.imshow(image.permute(1, 2, 0).numpy())
        axis.set_title(category)
        axis.axis("off")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = OUTPUT_DIR / f"mvtec_loader_check_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    preview_path = output_dir / "transformed_training_preview.png"

    fig.suptitle("MVTec AD — resized normal training samples")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(preview_path, dpi=150)
    plt.close(fig)

    report = {
        "batch_category": "bottle",
        "training_samples": len(loader.dataset),
        "training_batches": len(loader),
        "batch_shape": list(images.shape),
        "checked_categories": checked_categories,
        "preprocessing": {
            "color": "RGB",
            "size": [256, 256],
            "resize": "OpenCV INTER_AREA; direct square resize",
            "range": [0, 1],
            "augmentation": False,
        },
        "manifest_sha256": hashlib.sha256(
            MVTEC_MANIFEST.read_bytes()
        ).hexdigest(),
        "validation_images_loaded": False,
        "test_images_loaded": False,
    }

    (output_dir / "check.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"Category: {loader.dataset.category}")
    print(f"Training samples: {len(loader.dataset)}")
    print(f"Training batches: {len(loader)}")
    print(f"Image batch shape: {images.shape}")
    print(f"Image dtype: {images.dtype}")
    print(f"Categories checked: {len(checked_categories)}")
    print("Normal-image loader checks passed.")
    print(f"Preview saved: {preview_path}")
    print("Validation and test images were not loaded.")


if __name__ == "__main__":
    audit_mvtec()

if __name__ == "__main__":
    audit_mvtec()