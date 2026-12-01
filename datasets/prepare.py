"""Annotation validation, duplicate detection, group-aware splits and patch preparation.

Implementation pending.
"""
import hashlib
import json
from collections import Counter, defaultdict

from config import OUTPUT_DIR
from datasets.neu_det import NEUDataset


def audit_dataset():
    dataset = NEUDataset()

    image_class_counts = Counter()
    object_class_counts = Counter()
    label_combinations = Counter()

    multi_label_images = []
    duplicate_groups = defaultdict(list)
    seen_ids = set()

    for index in range(len(dataset)):
        sample = dataset[index]
        image_id = sample["image_id"]

        if image_id in seen_ids:
            raise ValueError(
                f"Multiple annotations reference image: {image_id}"
            )

        seen_ids.add(image_id)

        labels = sorted(set(sample["labels"]))

        # Each class is counted once per image.
        image_class_counts.update(labels)

        # Each annotated bounding box is counted separately.
        object_class_counts.update(sample["labels"])

        combination = " + ".join(labels)
        label_combinations[combination] += 1

        if len(labels) > 1:
            multi_label_images.append({
                "image_id": image_id,
                "labels": labels,
            })

        # Hash decoded pixels: detects identical image content
        # even when filenames or file metadata differ.
        image = sample["image"]

        digest = hashlib.sha256()
        digest.update(str(image.shape).encode("utf-8"))
        digest.update(str(image.dtype).encode("utf-8"))
        digest.update(image.tobytes())

        duplicate_groups[digest.hexdigest()].append(image_id)

    exact_duplicates = [
        image_ids
        for image_ids in duplicate_groups.values()
        if len(image_ids) > 1
    ]

    report = {
        "total_images": len(dataset),
        "single_label_images": len(dataset) - len(multi_label_images),
        "multi_label_images_count": len(multi_label_images),
        "images_containing_each_class": dict(image_class_counts),
        "annotated_objects_per_class": dict(object_class_counts),
        "label_combinations": dict(label_combinations),
        "multi_label_images": multi_label_images,
        "exact_duplicate_groups": exact_duplicates,
        "limitations": (
            "Checks exact decoded-pixel duplicates only. "
            "Near-duplicates and annotation correctness "
            "still require review."
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / "neu_dataset_audit.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"Total images: {report['total_images']}")
    print(f"Single-label images: {report['single_label_images']}")
    print(f"Multi-label images: {report['multi_label_images_count']}")
    print(f"Exact duplicate groups: {len(exact_duplicates)}")

    print("\nImages containing each class:")
    for label, count in sorted(image_class_counts.items()):
        print(f"  {label}: {count}")

    print("\nLabel combinations:")
    for combination, count in sorted(label_combinations.items()):
        print(f"  {combination}: {count}")

    print(f"\nAudit saved: {report_path}")




import random

from config import PROJECT_ROOT, NEU_CLASSES


def create_splits():
    dataset = NEUDataset()

    # Identical decoded images must remain together.
    groups = defaultdict(list)

    for index in range(len(dataset)):
        sample = dataset[index]
        image = sample["image"]

        digest = hashlib.sha256()
        digest.update(str(image.shape).encode("utf-8"))
        digest.update(str(image.dtype).encode("utf-8"))
        digest.update(image.tobytes())
        pixel_hash = digest.hexdigest()

        groups[pixel_hash].append({
            "image_id": sample["image_id"],
            "labels": sorted(set(sample["labels"])),
            "pixel_sha256": pixel_hash,
        })

    # Conflicting class labels on identical images need review.
    for records in groups.values():
        label_sets = {tuple(record["labels"]) for record in records}

        if len(label_sets) > 1:
            image_ids = [record["image_id"] for record in records]
            raise ValueError(
                "Identical images have different class labels. "
                f"Review their annotations first: {image_ids}"
            )

    grouped_records = list(groups.values())
    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    total_images = len(dataset)

    class_totals = Counter(
        label
        for group in grouped_records
        for record in group
        for label in record["labels"]
    )

    best_score = float("inf")
    best_splits = None

    # Try deterministic group shuffles and select the most
    # balanced split using sample counts and class presence.
    # This does not use model predictions or performance.
    for attempt in range(200):
        shuffled = grouped_records.copy()
        random.Random(42 + attempt).shuffle(shuffled)

        candidate = {"train": [], "val": [], "test": []}
        position = 0

        for group in shuffled:
            midpoint = position + len(group) / 2

            if midpoint < total_images * 0.70:
                split_name = "train"
            elif midpoint < total_images * 0.85:
                split_name = "val"
            else:
                split_name = "test"

            candidate[split_name].extend(group)
            position += len(group)

        score = 0.0

        for split_name, records in candidate.items():
            ratio = ratios[split_name]
            target_size = total_images * ratio

            score += (
                (len(records) - target_size) / max(target_size, 1)
            ) ** 2

            counts = Counter(
                label
                for record in records
                for label in record["labels"]
            )

            for label in NEU_CLASSES:
                target_count = class_totals[label] * ratio
                score += (
                    (counts[label] - target_count)
                    / max(target_count, 1)
                ) ** 2

        if score < best_score:
            best_score = score
            best_splits = candidate

    # Validate coverage and prevent cross-split leakage.
    all_ids = []
    hash_sets = {}

    for split_name, records in best_splits.items():
        records.sort(key=lambda record: record["image_id"])

        all_ids.extend(record["image_id"] for record in records)
        hash_sets[split_name] = {
            record["pixel_sha256"] for record in records
        }

        labels_present = {
            label
            for record in records
            for label in record["labels"]
        }

        if labels_present != set(NEU_CLASSES):
            raise ValueError(f"Missing classes in {split_name}")

    if len(all_ids) != total_images or len(set(all_ids)) != total_images:
        raise ValueError("Missing or repeated image IDs in split manifests")

    for left, right in (
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ):
        if hash_sets[left] & hash_sets[right]:
            raise ValueError(f"Duplicate leakage: {left} / {right}")

    manifest = {
        "dataset": "NEU-DET",
        "task": "multi_label_classification",
        "class_order": list(NEU_CLASSES),
        "base_seed": 42,
        "candidate_shuffles": 200,
        "target_ratios": ratios,
        "grouping": "exact_decoded_pixel_sha256",
        "method": "grouped_shuffle_with_class_balance_selection",
        "splits": best_splits,
    }

    split_dir = PROJECT_ROOT / "data" / "splits" / "neu_det"
    split_dir.mkdir(parents=True, exist_ok=True)

    output_path = split_dir / "manifest.json"
    content = json.dumps(manifest, indent=2)

    # Do not silently replace previously frozen splits.
    if output_path.exists():
        if output_path.read_text(encoding="utf-8") != content:
            raise FileExistsError(
                "An existing split manifest differs. "
                "Review the changes before replacing it."
            )
    else:
        output_path.write_text(content, encoding="utf-8")

    print("\nSplit summary:")

    for split_name, records in best_splits.items():
        counts = Counter(
            label
            for record in records
            for label in record["labels"]
        )

        print(f"\n{split_name.upper()}: {len(records)} images")

        for label in NEU_CLASSES:
            print(f"  {label}: {counts[label]}")

    print("\nImage-ID overlap: none")
    print("Exact-pixel duplicate overlap: none")
    print(f"Manifest saved: {output_path}")

def audit_near_duplicates():
    import csv
    from datetime import datetime, timezone

    import cv2
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from config import SPLIT_MANIFEST

    # Screening threshold, not a validated duplicate decision rule.
    max_hash_distance = 6

    manifest = json.loads(
        SPLIT_MANIFEST.read_text(encoding="utf-8")
    )

    dataset = NEUDataset()
    records = []
    fingerprints = []
    seen_ids = set()

    for split_name in ("train", "val", "test"):
        for record in manifest["splits"][split_name]:
            image_id = record["image_id"]

            if image_id in seen_ids:
                raise ValueError(f"Repeated manifest ID: {image_id}")

            seen_ids.add(image_id)
            image_path = dataset.image_paths[image_id]

            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError(f"Cannot read: {image_path}")

            # Confirm that the image still matches the saved manifest.
            digest = hashlib.sha256()
            digest.update(str(image.shape).encode("utf-8"))
            digest.update(str(image.dtype).encode("utf-8"))
            digest.update(image.tobytes())

            if digest.hexdigest() != record["pixel_sha256"]:
                raise ValueError(f"Image changed: {image_id}")

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            thumbnail = cv2.resize(
                gray,
                (32, 32),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float32)

            # Use 63 low-frequency coefficients; exclude average brightness.
            coefficients = cv2.dct(thumbnail)[:8, :8].flatten()[1:]
            fingerprint = coefficients > np.median(coefficients)

            fingerprints.append(fingerprint)
            records.append({
                "image_id": image_id,
                "split": split_name,
                "path": str(image_path),
            })

    fingerprints = np.stack(fingerprints)
    candidates = []
    comparisons = 0

    for left in range(len(records) - 1):
        distances = np.count_nonzero(
            fingerprints[left + 1:] != fingerprints[left],
            axis=1,
        )

        for offset, distance in enumerate(distances):
            right = left + 1 + offset

            if records[left]["split"] == records[right]["split"]:
                continue

            comparisons += 1

            if distance <= max_hash_distance:
                candidates.append({
                    "image_a": records[left]["image_id"],
                    "split_a": records[left]["split"],
                    "image_b": records[right]["image_id"],
                    "split_b": records[right]["split"],
                    "hash_distance": int(distance),
                    "review_status": "pending",
                })

    candidates.sort(
        key=lambda row: (
            row["hash_distance"],
            row["image_a"],
            row["image_b"],
        )
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    output_dir = OUTPUT_DIR / f"near_duplicate_audit_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    fields = [
        "image_a", "split_a",
        "image_b", "split_b",
        "hash_distance", "review_status",
    ]

    with (output_dir / "candidates.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(candidates)

    pair_counts = Counter(
        " / ".join(sorted([row["split_a"], row["split_b"]]))
        for row in candidates
    )

    summary = {
        "images_checked": len(records),
        "cross_split_pairs_compared": comparisons,
        "candidate_pairs": len(candidates),
        "candidate_pairs_by_split": dict(pair_counts),
        "method": "63_bit_DCT_visual_hash",
        "maximum_hash_distance": max_hash_distance,
        "manifest_sha256": hashlib.sha256(
            SPLIT_MANIFEST.read_bytes()
        ).hexdigest(),
        "test_performance_evaluated": False,
        "limitations": (
            "Candidate screening only. Similar textures can collide. "
            "Crops, shifts, rotations and flips may be missed. "
            "A zero-candidate result does not prove source independence."
        ),
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    # Preview up to 12 closest pairs; CSV retains every candidate.
    preview = candidates[:12]

    if preview:
        figure, axes = plt.subplots(
            len(preview),
            2,
            figsize=(8, 3 * len(preview)),
            squeeze=False,
        )

        for row_index, pair in enumerate(preview):
            for column, side in enumerate(("a", "b")):
                image_id = pair[f"image_{side}"]
                path = dataset.image_paths[image_id]
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

                axis = axes[row_index, column]
                axis.imshow(image, cmap="gray", vmin=0, vmax=255)
                axis.set_title(
                    f"{image_id} [{pair[f'split_{side}']}]\n"
                    f"Pair hash distance: {pair['hash_distance']}",
                    fontsize=9,
                )
                axis.axis("off")

        figure.tight_layout()
        figure.savefig(
            output_dir / "candidate_pairs.png",
            dpi=120,
            bbox_inches="tight",
        )
        plt.close(figure)

    print("Images checked:", len(records))
    print("Cross-split pairs compared:", comparisons)
    print("Candidate pairs:", len(candidates))

    for pair_name, count in sorted(pair_counts.items()):
        print(f"  {pair_name}: {count}")

    print("\nNo images, annotations or splits were modified.")
    print("Test performance was not evaluated.")
    print("Results saved:", output_dir)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--near-duplicates", action="store_true")
    args = parser.parse_args()

    if args.near_duplicates:
        audit_near_duplicates()
    else:
        audit_dataset()
        create_splits()