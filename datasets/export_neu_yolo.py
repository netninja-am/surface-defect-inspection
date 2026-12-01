"""Export fixed NEU development splits; test images are never exported."""
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml

from config import OUTPUT_DIR, SPLIT_MANIFEST, NEU_CLASSES
from datasets.neu_det import NEUDetectionDataset


def xyxy_to_yolo(boxes, width, height):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.column_stack((
        (boxes[:, 0] + boxes[:, 2]) / (2 * width),
        (boxes[:, 1] + boxes[:, 3]) / (2 * height),
        (boxes[:, 2] - boxes[:, 0]) / width,
        (boxes[:, 3] - boxes[:, 1]) / height,
    ))


def yolo_to_xyxy(boxes, width, height):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.column_stack((
        (boxes[:, 0] - boxes[:, 2] / 2) * width,
        (boxes[:, 1] - boxes[:, 3] / 2) * height,
        (boxes[:, 0] + boxes[:, 2] / 2) * width,
        (boxes[:, 1] + boxes[:, 3] / 2) * height,
    ))


def annotation_hash(dataset):
    digest = hashlib.sha256()
    for record in dataset.records:
        image_id = record["image_id"]
        path = dataset.raw_dataset.annotation_files[dataset.index_by_id[image_id]]
        digest.update(image_id.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def remove_exact_duplicate_boxes(boxes, labels):
    """Keep first occurrence; only identical class AND xyxy counts as duplicate."""
    keep, removed, seen = [], [], set()
    for index, (box, label) in enumerate(zip(boxes, labels)):
        key = (int(label), *map(float, box))
        if key in seen:
            removed.append({
                "class_id": int(label), "xyxy": list(map(float, box)),
                "source_row_index": index,
            })
        else:
            seen.add(key)
            keep.append(index)
    return boxes[keep], labels[keep], removed


def export_neu_yolo():
    reference_run = OUTPUT_DIR / "checkpoints" / "neu_retinanet_20261112_054656_543490"
    settings = json.loads((reference_run / "settings.json").read_text(encoding="utf-8"))
    datasets = {split: NEUDetectionDataset(split) for split in ("train", "val")}
    manifest_hash = hashlib.sha256(SPLIT_MANIFEST.read_bytes()).hexdigest()
    if manifest_hash != settings["manifest_sha256"]:
        raise ValueError("Manifest differs from the RetinaNet run.")
    if settings["class_order"] != list(NEU_CLASSES):
        raise ValueError("Class order differs from the RetinaNet run.")
    for split, dataset in datasets.items():
        if dataset.annotations_sha256 != settings[f"{split}_annotations_sha256"]:
            raise ValueError(f"{split} annotations differ from the RetinaNet run.")
    output = OUTPUT_DIR / "datasets" / (
        f"neu_yolo_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}"
    )
    output.mkdir(parents=True, exist_ok=False)
    # Write data.yaml only after all export verification succeeds.
    report = {
        "reference_retinanet_run": str(reference_run.resolve()),
        "manifest_sha256": manifest_hash,
        "class_to_yolo_id": {name: i for i, name in enumerate(NEU_CLASSES)},
        "box_policy": "Preserved XML xyxy converted to normalized xywh; no offset",
        "test_images_exported": False,
        "duplicate_policy": "Remove exact repeated class+xyxy rows from training export only.",
        "comparison_note": (
            "RetinaNet trained with original repeated rows. YOLO training export "
            "removes two repeats; validation annotations and image splits are identical. "
            "This is a baseline comparison, not a strictly controlled architecture-only experiment."
        ),
        "splits": {},
    }
    for split, dataset in datasets.items():
        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        counts = {name: 0 for name in NEU_CLASSES}
        rows = []
        duplicate_log = []
        max_error = 0.0
        for index, record in enumerate(dataset.records):
            image, target = dataset[index]  # Verifies manifest pixels and labels.
            height, width = image.shape[-2:]
            image_id = record["image_id"]
            if Path(image_id).name != image_id or "/" in image_id or "\\" in image_id:
                raise ValueError(f"Unexpected image ID: {image_id}")
            boxes = target["boxes"].numpy().astype(np.float64)
            labels = target["labels"].numpy().astype(np.int64) - 1
            source_box_count = len(boxes)
            boxes, labels, removed = remove_exact_duplicate_boxes(boxes, labels)
            if removed:
                if split != "train":
                    raise ValueError(f"Unexpected validation duplicates: {image_id}")
                duplicate_log.append({"image_id": image_id, "removed": removed})
            normalized = xyxy_to_yolo(boxes, width, height)
            if not np.isfinite(normalized).all() or not (
                (normalized >= 0).all() and (normalized <= 1).all()
                and (normalized[:, 2:] > 0).all()
            ):
                raise ValueError(f"Invalid normalized boxes: {image_id}")
            lines = [
                str(int(label)) + " " + " ".join(f"{value:.10f}" for value in box)
                for label, box in zip(labels, normalized)
            ]
            if len(set(lines)) != len(lines):
                raise ValueError(
                    f"Distinct boxes collide after coordinate serialization: {image_id}."
                )
            label_path = label_dir / f"{image_id}.txt"
            label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            parsed = np.loadtxt(label_path, ndmin=2)
            if parsed.shape != (len(boxes), 5) or not np.array_equal(parsed[:, 0], labels):
                raise RuntimeError(f"Label round-trip failed: {image_id}")
            error = float(np.max(np.abs(yolo_to_xyxy(parsed[:, 1:], width, height) - boxes)))
            if error > 1e-4:
                raise RuntimeError(f"Box round-trip error: {image_id}: {error}")
            max_error = max(max_error, error)
            source = dataset.raw_dataset.image_paths[image_id]
            destination = image_dir / source.name
            shutil.copy2(source, destination)
            source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            if hashlib.sha256(destination.read_bytes()).hexdigest() != source_hash:
                raise RuntimeError("Image copy verification failed")
            # Verify the copied file matches the tensor that was hash-checked.
            decoded = cv2.imread(str(destination))
            expected = np.rint(image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            if decoded is None or not np.array_equal(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), expected):
                raise RuntimeError(f"Copied pixels differ: {image_id}")
            for label in labels:
                counts[NEU_CLASSES[int(label)]] += 1
            rows.append({
                "image_id": image_id, "image": destination.relative_to(output).as_posix(),
                "label": label_path.relative_to(output).as_posix(),
                "source_pixel_sha256": record["pixel_sha256"],
                "image_file_sha256": source_hash,
                "label_file_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest(),
                "boxes": len(boxes), "source_boxes": source_box_count,
                "duplicate_boxes_removed": len(removed),
            })
            if (index + 1) % 200 == 0 or index + 1 == len(dataset):
                print(f"{split}: {index + 1}/{len(dataset)} images verified", flush=True)
        if annotation_hash(dataset) != dataset.annotations_sha256:
            raise RuntimeError("Annotations changed during export")
        if split == "train":
            actual = {
                item["image_id"]: [(r["class_id"], *r["xyxy"]) for r in item["removed"]]
                for item in duplicate_log
            }
            expected = {
                "crazing_120": [(0, 1.0, 81.0, 117.0, 146.0)],
                "inclusion_62": [(1, 39.0, 77.0, 59.0, 140.0)],
            }
            if actual != expected:
                raise ValueError(f"Duplicate findings differ from the reviewed audit: {actual}")
        report["splits"][split] = {
            "images": len(rows), "boxes_per_class": counts,
            "duplicate_boxes_removed": sum(len(item["removed"]) for item in duplicate_log),
            "duplicate_details": duplicate_log,
            "annotations_sha256": dataset.annotations_sha256,
            "max_round_trip_error_pixels": max_error, "records": rows,
        }
    if hashlib.sha256(SPLIT_MANIFEST.read_bytes()).hexdigest() != manifest_hash:
        raise RuntimeError("Manifest changed during export")
    (output / "export_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    config = {
        "path": output.resolve().as_posix(),
        "train": "images/train", "val": "images/val",
        "names": dict(enumerate(NEU_CLASSES)),
    }
    yaml_path = output / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print("\nNEU YOLO export: PASS")
    for split, info in report["splits"].items():
        print(f"{split}: {info['images']} images | boxes: {sum(info['boxes_per_class'].values())}")
        print(f"  Maximum box round-trip error: {info['max_round_trip_error_pixels']:.10f} pixels")
    print("Training duplicate boxes removed: 2 (crazing_120, inclusion_62)")
    print("Validation duplicate boxes removed: 0")
    print("YOLO class IDs: 0-5; same class order as RetinaNet.")
    print("YAML:", yaml_path.resolve())
    print("Source images, XML files, and split manifest unchanged.")
    print("No test images exported. No model training performed.")
    return output


if __name__ == "__main__":
    export_neu_yolo()
