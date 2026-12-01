"""GC10-DET images, annotations and dataset-specific class mapping.

Implementation pending.
"""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import json
import xml.etree.ElementTree as ET

from config import PROJECT_ROOT, OUTPUT_DIR


GC10_ROOT = PROJECT_ROOT / "data" / "raw" / "gc10_det"


def inspect_gc10_pairing():
    image_paths = sorted(
        path for path in GC10_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() == ".jpg"
    )
    xml_paths = sorted(
        path for path in GC10_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() == ".xml"
    )

    if not image_paths or not xml_paths:
        raise FileNotFoundError("GC10 images or XML annotations are missing.")

    def relative(path):
        return path.relative_to(GC10_ROOT).as_posix()

    images_by_name = defaultdict(list)
    for path in image_paths:
        images_by_name[path.name.casefold()].append(path)

    annotations_by_name = defaultdict(list)
    class_counts = Counter()
    errors = []
    filename_stem_mismatches = []
    annotation_records = []

    for path in xml_paths:
        try:
            root = ET.parse(path).getroot()
            filename = (root.findtext("filename") or "").strip()

            if not filename:
                raise ValueError("Missing <filename>.")

            # Handle either slash convention without using the old XML path.
            filename = filename.replace("\\", "/").rsplit("/", 1)[-1]
            key = filename.casefold()
            annotations_by_name[key].append(path)

            if path.stem.casefold() != Path(filename).stem.casefold():
                filename_stem_mismatches.append({
                    "xml": relative(path),
                    "filename": filename,
                })

            names = []
            for obj in root.findall("object"):
                name = (obj.findtext("name") or "").strip()
                if not name:
                    raise ValueError("An object has no class name.")
                names.append(name)

            class_counts.update(names)
            annotation_records.append({
                "xml": relative(path),
                "filename": filename,
                "declared_folder": root.findtext("folder"),
                "labels": sorted(set(names)),
                "object_count": len(names),
            })

        except (ET.ParseError, ValueError, OSError) as error:
            errors.append({
                "xml": relative(path),
                "error": str(error),
            })

    unmatched_images = [
        relative(path)
        for path in image_paths
        if path.name.casefold() not in annotations_by_name
    ]

    orphan_annotations = [
        relative(path)
        for name, paths in annotations_by_name.items()
        if name not in images_by_name
        for path in paths
    ]

    repeated_image_names = {
        name: [relative(path) for path in paths]
        for name, paths in images_by_name.items()
        if len(paths) > 1
    }

    repeated_annotation_targets = {
        name: [relative(path) for path in paths]
        for name, paths in annotations_by_name.items()
        if len(paths) > 1
    }

    unambiguous_pairs = sum(
        len(images_by_name.get(name, [])) == 1 and len(paths) == 1
        for name, paths in annotations_by_name.items()
    )

    report = {
        "image_files": len(image_paths),
        "xml_files": len(xml_paths),
        "unique_image_filenames": len(images_by_name),
        "unambiguous_filename_pairs": unambiguous_pairs,
        "images_without_filename_match": unmatched_images,
        "annotations_without_image_match": orphan_annotations,
        "repeated_image_filenames": repeated_image_names,
        "repeated_annotation_targets": repeated_annotation_targets,
        "xml_filename_stem_mismatches": filename_stem_mismatches,
        "annotation_errors": errors,
        "object_counts_by_raw_class": dict(sorted(class_counts.items())),
        "annotations": annotation_records,
        "note": (
            "Filename pairing inspection only. Image pixels, dimensions, "
            "bounding-box validity and exact duplicates are not yet checked. "
            "No files were modified."
        ),
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = OUTPUT_DIR / f"gc10_pairing_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    report_path = output_dir / "pairing_report.json"
    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"Image files: {len(image_paths)}")
    print(f"XML files: {len(xml_paths)}")
    print(f"Unique image filenames: {len(images_by_name)}")
    print(f"Unambiguous filename pairs: {unambiguous_pairs}")
    print(f"Images without filename match: {len(unmatched_images)}")
    print(f"Annotations without image match: {len(orphan_annotations)}")
    print(f"Repeated image filename groups: {len(repeated_image_names)}")
    print(f"Repeated annotation targets: {len(repeated_annotation_targets)}")
    print(f"XML/filename stem mismatches: {len(filename_stem_mismatches)}")
    print(f"Annotation errors: {len(errors)}")

    print("\nObjects per raw annotation class:")
    for name, count in sorted(class_counts.items()):
        print(f"  {name}: {count}")

    if unmatched_images:
        print("\nImages without filename match — first 25:")
        for name in unmatched_images[:25]:
            print(f"  {name}")

    if repeated_image_names:
        print("\nRepeated image filenames — first 25 groups:")
        for name, paths in list(repeated_image_names.items())[:25]:
            print(f"  {name}: {paths}")

    if errors:
        print("\nAnnotation errors — first 10:")
        for error in errors[:10]:
            print(f"  {error}")

    print(f"\nReport saved: {report_path}")
    print("No dataset files were modified.")

def inspect_gc10_anomalies():
    import hashlib
    import cv2
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    image_paths = sorted(
        path for path in GC10_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() == ".jpg"
    )
    xml_paths = sorted(
        path for path in GC10_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() == ".xml"
    )

    def relative(path):
        return path.relative_to(GC10_ROOT).as_posix()

    def decoded_hash(path):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Cannot decode: {path}")

        digest = hashlib.sha256()
        digest.update(str(image.shape).encode())
        digest.update(str(image.dtype).encode())
        digest.update(np.ascontiguousarray(image).tobytes())
        return digest.hexdigest()

    images_by_name = defaultdict(list)
    for path in image_paths:
        images_by_name[path.name.casefold()].append(path)

    repeated_groups = []
    for name, paths in sorted(images_by_name.items()):
        if len(paths) < 2:
            continue

        hashes = {relative(path): decoded_hash(path) for path in paths}
        identical = len(set(hashes.values())) == 1

        repeated_groups.append({
            "filename": name,
            "identical_decoded_pixels": identical,
            "hashes": hashes,
        })
        print(f"{name}: {'IDENTICAL' if identical else 'DIFFERENT'}")

    unusual_names = {"10_yaozhe", "10_yaozhed", "d"}
    unusual_objects = []
    preview_cases = {}
    examples_per_label = Counter()

    for xml_path in xml_paths:
        root = ET.parse(xml_path).getroot()
        filename = (root.findtext("filename") or "").strip()
        filename = filename.replace("\\", "/").rsplit("/", 1)[-1]

        for object_index, obj in enumerate(root.findall("object")):
            name = (obj.findtext("name") or "").strip()
            if name not in unusual_names:
                continue

            bbox = obj.find("bndbox")
            coordinates = {
                key: bbox.findtext(key) if bbox is not None else None
                for key in ("xmin", "ymin", "xmax", "ymax")
            }

            unusual_objects.append({
                "xml": relative(xml_path),
                "filename": filename,
                "declared_folder": root.findtext("folder"),
                "object_index": object_index,
                "raw_label": name,
                "box": coordinates,
            })

            # Show every "d" case, plus three examples of each variant.
            if name == "d" or examples_per_label[name] < 3:
                preview_cases[str(xml_path)] = (xml_path, filename)
                examples_per_label[name] += 1

            if name == "d":
                print("\nUNKNOWN LABEL 'd'")
                print(f"XML: {relative(xml_path)}")
                print(f"Image: {filename}")
                print(f"Declared folder: {root.findtext('folder')}")
                print(ET.tostring(obj, encoding="unicode"))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = OUTPUT_DIR / f"gc10_anomalies_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    preview_paths = []
    preview_errors = []

    for xml_path, filename in preview_cases.values():
        candidates = images_by_name.get(filename.casefold(), [])

        # Render every candidate if the same filename occurs in two folders.
        for image_path in candidates:
            image = cv2.imread(str(image_path))
            if image is None:
                preview_errors.append(f"Unreadable: {relative(image_path)}")
                continue

            root = ET.parse(xml_path).getroot()
            fig, axis = plt.subplots(figsize=(14, 7))
            axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

            for index, obj in enumerate(root.findall("object")):
                name = (obj.findtext("name") or "").strip()
                bbox = obj.find("bndbox")

                try:
                    x1, y1, x2, y2 = [
                        float(bbox.findtext(key))
                        for key in ("xmin", "ymin", "xmax", "ymax")
                    ]
                    if not np.isfinite([x1, y1, x2, y2]).all():
                        raise ValueError("Non-finite coordinates")
                    if x2 <= x1 or y2 <= y1:
                        raise ValueError("Non-positive box size")
                except (AttributeError, TypeError, ValueError) as error:
                    preview_errors.append(
                        f"{relative(xml_path)}, object {index}: {error}"
                    )
                    continue

                color = "red" if name == "d" else "yellow"
                axis.add_patch(Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    fill=False,
                    edgecolor=color,
                    linewidth=2,
                ))
                axis.text(
                    x1, y1, f"{index}: {name}",
                    color="black",
                    fontsize=10,
                    bbox={"facecolor": color, "alpha": 0.85},
                )

            height, width = image.shape[:2]
            axis.set_xlim(0, width)
            axis.set_ylim(height, 0)
            axis.set_title(
                f"{relative(image_path)}\n"
                "Raw XML coordinates — diagnostic preview"
            )
            axis.axis("off")
            fig.tight_layout()

            preview_path = output_dir / (
                f"{image_path.parent.name}_{image_path.stem}.png"
            )
            fig.savefig(preview_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            preview_paths.append(str(preview_path))

    report = {
        "repeated_filename_groups": repeated_groups,
        "unusual_objects": unusual_objects,
        "preview_paths": preview_paths,
        "preview_errors": preview_errors,
        "note": (
            "Diagnostic inspection only. No labels were corrected, "
            "images removed, or splits created. Coordinates are displayed "
            "as stored; coordinate convention is not yet normalized."
        ),
    }

    report_path = output_dir / "anomalies.json"
    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    identical_count = sum(
        group["identical_decoded_pixels"] for group in repeated_groups
    )
    print(f"\nRepeated filename groups: {len(repeated_groups)}")
    print(f"Identical-pixel groups: {identical_count}")
    print(f"Different-pixel groups: {len(repeated_groups) - identical_count}")
    print(f"Unusual-label objects recorded: {len(unusual_objects)}")
    print(f"Preview errors: {len(preview_errors)}")
    print(f"Results saved: {output_dir}")
    print("No dataset files were modified.")

def audit_gc10_dataset():
    import hashlib
    import math
    import cv2
    import numpy as np

    class_names = {
        1: "punching_hole",
        2: "welding_line",
        3: "crescent_gap",
        4: "water_spot",
        5: "oil_spot",
        6: "silk_spot",
        7: "inclusion",
        8: "rolled_pit",
        9: "crease",
        10: "waist_folding",
    }

    raw_to_id = {
        "1_chongkong": 1,
        "2_hanfeng": 2,
        "3_yueyawan": 3,
        "4_shuiban": 4,
        "5_youban": 5,
        "6_siban": 6,
        "7_yiwu": 7,
        "8_yahen": 8,
        "9_zhehen": 9,
        "10_yaozhe": 10,
        "10_yaozhed": 10,
    }

    def relative(path):
        return path.relative_to(GC10_ROOT).as_posix()

    def file_hash(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    image_paths = sorted(
        path for path in GC10_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() == ".jpg"
    )
    xml_paths = sorted(
        path for path in GC10_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() == ".xml"
    )

    if not image_paths or not xml_paths:
        raise FileNotFoundError("Images or XML annotations are missing.")

    image_info = {}
    images_by_name = defaultdict(list)
    pixel_groups = defaultdict(list)
    errors = []
    exclusions = []
    blocked_hashes = set()
    raw_counts = Counter()
    zero_minimum_boxes = 0

    # Decode every image, including currently unmatched images.
    for index, path in enumerate(image_paths):
        images_by_name[path.name.casefold()].append(path)

        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            errors.append({
                "file": relative(path),
                "error": "Image cannot be decoded",
            })
            continue

        digest = hashlib.sha256()
        digest.update(str(image.shape).encode())
        digest.update(str(image.dtype).encode())
        digest.update(np.ascontiguousarray(image).tobytes())
        image_hash = digest.hexdigest()

        image_info[path] = {
            "height": int(image.shape[0]),
            "width": int(image.shape[1]),
            "image_sha256": image_hash,
        }
        pixel_groups[image_hash].append(relative(path))

        if (index + 1) % 500 == 0:
            print(f"Decoded {index + 1}/{len(image_paths)} images")

    candidates = []
    targeted_names = set()

    for xml_path in xml_paths:
        paths = []
        try:
            root = ET.parse(xml_path).getroot()
            filename = (root.findtext("filename") or "").strip()
            filename = filename.replace("\\", "/").rsplit("/", 1)[-1]
            if not filename:
                raise ValueError("Missing filename")

            key = filename.casefold()
            if key in targeted_names:
                raise ValueError("Multiple XML files target the same filename")
            targeted_names.add(key)

            paths = images_by_name.get(key, [])
            if not paths:
                raise ValueError("No matching image")
            if any(path not in image_info for path in paths):
                raise ValueError("A matching image could not be decoded")

            matching_hashes = {
                image_info[path]["image_sha256"] for path in paths
            }
            if len(matching_hashes) != 1:
                raise ValueError("Same filename has different image pixels")

            # Prefer the XML folder when it matches an actual candidate.
            declared_folder = (root.findtext("folder") or "").strip()
            image_path = next(
                (p for p in paths if p.parent.name == declared_folder),
                paths[0],
            )
            info = image_info[image_path]
            width, height = info["width"], info["height"]

            xml_width = int(root.findtext("size/width"))
            xml_height = int(root.findtext("size/height"))
            if (xml_width, xml_height) != (width, height):
                raise ValueError(
                    f"XML size {xml_width}x{xml_height} differs from "
                    f"image size {width}x{height}"
                )

            objects = []
            unknown_labels = []

            for obj in root.findall("object"):
                raw_label = (obj.findtext("name") or "").strip()
                raw_counts[raw_label] += 1

                if raw_label not in raw_to_id:
                    unknown_labels.append(raw_label)

                box = obj.find("bndbox")
                if box is None:
                    raise ValueError("Object is missing its bounding box")

                coords = [
                    float(box.findtext(field))
                    for field in ("xmin", "ymin", "xmax", "ymax")
                ]
                if not all(math.isfinite(value) for value in coords):
                    raise ValueError("Non-finite bounding-box coordinates")

                x1, y1, x2, y2 = coords
                if not (0 <= x1 < x2 <= width):
                    raise ValueError(f"Invalid horizontal box bounds: {coords}")
                if not (0 <= y1 < y2 <= height):
                    raise ValueError(f"Invalid vertical box bounds: {coords}")

                zero_minimum_boxes += int(x1 == 0 or y1 == 0)

                difficult = int(obj.findtext("difficult", "0"))
                truncated = int(obj.findtext("truncated", "0"))
                if difficult not in (0, 1) or truncated not in (0, 1):
                    raise ValueError("Invalid difficult/truncated flag")

                objects.append({
                    "raw_label": raw_label,
                    "class_id": raw_to_id.get(raw_label),
                    "box_raw_xyxy": coords,
                    "difficult": difficult,
                    "truncated": truncated,
                })

            if not objects:
                blocked_hashes.add(info["image_sha256"])
                exclusions.append({
                    "xml": relative(xml_path),
                    "image_paths": [relative(p) for p in paths],
                    "reason": (
                        "Empty XML annotation; image is not confirmed "
                        "defect-free. Excluded from supervised splits."
                    ),
                })
                continue

            if unknown_labels:
                blocked_hashes.add(info["image_sha256"])
                exclusions.append({
                    "xml": relative(xml_path),
                    "image_paths": [relative(p) for p in paths],
                    "reason": "Unknown label; entire image excluded",
                    "unknown_labels": sorted(set(unknown_labels)),
                })
                continue

            candidates.append({
                "image_id": filename,
                "image": relative(image_path),
                "image_aliases": [relative(p) for p in paths],
                "annotation": relative(xml_path),
                "annotation_sha256": file_hash(xml_path),
                **info,
                "labels": sorted({obj["class_id"] for obj in objects}),
                "objects": objects,
            })

        except (ET.ParseError, ValueError, TypeError, OSError) as error:
            errors.append({
                "file": relative(xml_path),
                "error": str(error),
            })
            # Avoid retaining a duplicate of an image with invalid annotations.
            for path in paths:
                if path in image_info:
                    blocked_hashes.add(image_info[path]["image_sha256"])

    unmatched = [
        relative(path)
        for path in image_paths
        if path.name.casefold() not in targeted_names
    ]

    # Check identical pixels even when filenames differ.
    candidates_by_hash = defaultdict(list)
    for record in candidates:
        candidates_by_hash[record["image_sha256"]].append(record)

    retained = []
    conflicts = []

    def annotation_signature(record):
        return tuple(sorted(
            (
                obj["class_id"],
                tuple(obj["box_raw_xyxy"]),
                obj["difficult"],
                obj["truncated"],
            )
            for obj in record["objects"]
        ))

    for image_hash, group in sorted(candidates_by_hash.items()):
        if image_hash in blocked_hashes:
            exclusions.append({
                "image_ids": [row["image_id"] for row in group],
                "reason": "Identical pixels to an excluded/invalid image",
            })
            continue

        signatures = {annotation_signature(row) for row in group}
        if len(signatures) != 1:
            conflicts.append({
                "image_sha256": image_hash,
                "image_ids": [row["image_id"] for row in group],
                "annotations": [row["annotation"] for row in group],
            })
            continue

        group = sorted(group, key=lambda row: row["image"])
        record = group[0].copy()
        record["all_pixel_identical_paths"] = pixel_groups[image_hash]
        record["equivalent_annotations"] = [
            row["annotation"] for row in group
        ]
        retained.append(record)

    retained.sort(key=lambda row: row["image_id"])

    image_counts = Counter()
    object_counts = Counter()
    for record in retained:
        image_counts.update(record["labels"])
        object_counts.update(obj["class_id"] for obj in record["objects"])

    duplicate_groups = [
        {"image_sha256": key, "paths": paths}
        for key, paths in pixel_groups.items()
        if len(paths) > 1
    ]

    description_path = GC10_ROOT / "Defects Description.xlsx"

    report = {
        "dataset": "GC10-DET",
        "class_names": class_names,
        "raw_label_to_class_id": raw_to_id,
        "label_policy": {
            "10_yaozhed": (
                "Project alias for canonical 10_yaozhe. "
                "Based on shared class prefix, supplied class descriptions "
                "and reviewed examples; not an author-issued correction."
            ),
            "unknown_labels": "Exclude the entire image and pixel duplicates",
        },
        "description_sha256": (
            file_hash(description_path) if description_path.exists() else None
        ),
        "coordinate_policy": (
            "Raw XML coordinates preserved. Bounds checked against image "
            "dimensions. Zero-based versus one-based convention remains "
            "to be resolved before detector target conversion."
        ),
        "image_files": len(image_paths),
        "xml_files": len(xml_paths),
        "decoded_images": len(image_info),
        "images_without_xml": unmatched,
        "raw_object_counts": dict(sorted(raw_counts.items())),
        "boxes_with_zero_minimum": zero_minimum_boxes,
        "exact_pixel_duplicate_groups": duplicate_groups,
        "conflicting_duplicate_annotations": conflicts,
        "errors": errors,
        "exclusions": exclusions,
        "retained_unique_images": len(retained),
        "retained_images_per_class": dict(sorted(image_counts.items())),
        "retained_objects_per_class": dict(sorted(object_counts.items())),
        "class_10_reference_count": 150,
        "class_10_observed_raw_count": (
            raw_counts["10_yaozhe"] + raw_counts["10_yaozhed"]
        ),
        "records": retained,
        "structural_checks_passed": not errors and not conflicts,
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = OUTPUT_DIR / f"gc10_audit_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    report_path = output_dir / "audit.json"
    report_path.write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print(f"\nImage files: {len(image_paths)}")
    print(f"Decoded images: {len(image_info)}")
    print(f"XML files: {len(xml_paths)}")
    print(f"Images without XML: {len(unmatched)}")
    print(f"Exact-pixel duplicate groups: {len(duplicate_groups)}")
    print(f"Conflicting duplicate annotations: {len(conflicts)}")
    print(f"Audit errors: {len(errors)}")
    print(f"Boxes with zero minimum coordinate: {zero_minimum_boxes}")
    print(f"Retained unique annotated images: {len(retained)}")

    print("\nRetained class counts:")
    for class_id, name in class_names.items():
        print(
            f"  {class_id:2d} {name:16s}"
            f" | Images: {image_counts[class_id]:4d}"
            f" | Objects: {object_counts[class_id]:4d}"
        )

    print("\nClass 10 reference objects: 150")
    print(
        "Class 10 observed XML objects:",
        report["class_10_observed_raw_count"],
    )

    for error in errors[:20]:
        print("ERROR:", error)
    for conflict in conflicts[:10]:
        print("CONFLICT:", conflict)

    print(f"\nAudit saved: {report_path}")
    print("No images or XML annotations were modified.")
    print("No splits, training or test evaluation were performed.")

def create_gc10_splits():
    import hashlib
    import cv2
    import numpy as np

    audit_path = (
        OUTPUT_DIR
        / "gc10_audit_20261102_110538_269937"
        / "audit.json"
    )
    manifest_path = (
        PROJECT_ROOT / "data" / "splits" / "gc10_det" / "manifest.json"
    )

    if manifest_path.exists():
        raise FileExistsError(
            f"Split manifest already exists: {manifest_path}\n"
            "Keep the existing split fixed."
        )

    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    if (
        not audit["structural_checks_passed"]
        or audit["errors"]
        or audit["conflicting_duplicate_annotations"]
    ):
        raise ValueError("Resolve audit errors before creating splits.")

    records = sorted(audit["records"], key=lambda row: row["image_id"])
    if not records:
        raise ValueError("No audited records found.")

    ids = [row["image_id"] for row in records]
    hashes = [row["image_sha256"] for row in records]

    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate image IDs remain.")
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate image pixels remain.")

    print("Verifying retained images and annotations...")

    for index, record in enumerate(records):
        image_path = GC10_ROOT / record["image"]
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)

        if image is None:
            raise ValueError(f"Cannot decode: {image_path}")

        digest = hashlib.sha256()
        digest.update(str(image.shape).encode())
        digest.update(str(image.dtype).encode())
        digest.update(np.ascontiguousarray(image).tobytes())

        if digest.hexdigest() != record["image_sha256"]:
            raise ValueError(f"Image changed: {record['image_id']}")

        annotation_path = GC10_ROOT / record["annotation"]
        annotation_hash = hashlib.sha256(
            annotation_path.read_bytes()
        ).hexdigest()

        if annotation_hash != record["annotation_sha256"]:
            raise ValueError(f"Annotation changed: {record['annotation']}")

        if (index + 1) % 500 == 0:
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

    # Independent image-level presence indicators for the ten classes.
    labels = np.zeros((total, 10), dtype=np.int64)
    for index, record in enumerate(records):
        for class_id in record["labels"]:
            if class_id not in range(1, 11):
                raise ValueError(f"Invalid class ID: {class_id}")
            labels[index, class_id - 1] = 1

    if not np.all(labels.sum(axis=1) > 0):
        raise ValueError("Unexpected image with no known defect labels.")

    desired = fractions[:, None] * labels.sum(axis=0)[None, :]
    capacity = sizes.copy()
    remaining = np.ones(total, dtype=bool)
    assignment = np.full(total, -1, dtype=np.int64)

    # Allocate rare classes first; proportions are approximate.
    while remaining.any():
        counts = labels[remaining].sum(axis=0)
        present = np.flatnonzero(counts > 0)
        rarest = int(present[np.argmin(counts[present])])

        candidates = np.flatnonzero(
            remaining & (labels[:, rarest] == 1)
        )
        rng.shuffle(candidates)

        for index in candidates:
            available = np.flatnonzero(capacity > 0)
            deficits = desired[available, rarest]
            choices = available[
                np.isclose(deficits, deficits.max(), rtol=0, atol=1e-12)
            ]

            available_capacity = capacity[choices]
            choices = choices[
                available_capacity == available_capacity.max()
            ]
            selected = int(rng.choice(choices))

            assignment[index] = selected
            remaining[index] = False
            capacity[selected] -= 1
            desired[selected] -= labels[index]

    if (assignment < 0).any() or capacity.any():
        raise RuntimeError("Split allocation failed.")

    splits = {
        name: [
            record
            for index, record in enumerate(records)
            if assignment[index] == split_index
        ]
        for split_index, name in enumerate(split_names)
    }

    id_sets = [
        {row["image_id"] for row in splits[name]}
        for name in split_names
    ]
    hash_sets = [
        {row["image_sha256"] for row in splits[name]}
        for name in split_names
    ]

    for left, right in ((0, 1), (0, 2), (1, 2)):
        if not id_sets[left].isdisjoint(id_sets[right]):
            raise RuntimeError("Image-ID overlap detected.")
        if not hash_sets[left].isdisjoint(hash_sets[right]):
            raise RuntimeError("Exact-pixel overlap detected.")

    summary = {}
    for name, rows in splits.items():
        class_counts = {
            str(class_id): sum(
                class_id in row["labels"] for row in rows
            )
            for class_id in range(1, 11)
        }

        if not all(class_counts.values()):
            raise ValueError(f"{name}: at least one class is absent.")

        summary[name] = {
            "images": len(rows),
            "objects": sum(len(row["objects"]) for row in rows),
            "multi_label_images": sum(
                len(row["labels"]) > 1 for row in rows
            ),
            "images_per_class": class_counts,
        }

    manifest = {
        "dataset": "GC10-DET",
        "seed": seed,
        "method": "rarest-label-first image-level allocation",
        "fractions": dict(zip(split_names, fractions.tolist())),
        "audit_sha256": hashlib.sha256(
            audit_path.read_bytes()
        ).hexdigest(),
        "class_names": audit["class_names"],
        "raw_label_to_class_id": audit["raw_label_to_class_id"],
        "label_policy": audit["label_policy"],
        "coordinate_policy": audit["coordinate_policy"],
        "excluded_images_without_xml": audit["images_without_xml"],
        "exclusions": audit["exclusions"],
        "class_10_reference_count": audit["class_10_reference_count"],
        "class_10_observed_raw_count": audit["class_10_observed_raw_count"],
        "summary": summary,
        "splits": splits,
        "note": (
            "One retained record per exact-pixel group. Future crops and "
            "augmentations inherit the source image split. Exact-duplicate "
            "checks do not rule out near-duplicate or acquisition-sequence "
            "similarity. Test performance has not been evaluated."
        ),
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print("\nSPLIT SUMMARY")
    for name, details in summary.items():
        print(
            f"\n{name.upper()}: {details['images']} images"
            f" | Objects: {details['objects']}"
            f" | Multi-label: {details['multi_label_images']}"
        )
        for class_id, count in details["images_per_class"].items():
            class_name = audit["class_names"][class_id]
            print(f"  {class_id:>2} {class_name}: {count}")

    print("\nImage-ID overlap: none")
    print("Exact-pixel overlap: none")
    print(f"Manifest saved: {manifest_path}")
    print("No source images or XML files were modified.")
    print("No training or test evaluation was performed.")

import torch
from torch.utils.data import Dataset, DataLoader


GC10_MANIFEST = (
    PROJECT_ROOT / "data" / "splits" / "gc10_det" / "manifest.json"
)


class GC10DetectionDataset(Dataset):
    BOX_POLICY = "Assume VOC one-based inclusive; convert to zero-based xyxy"

    def __init__(self, split="train", augment=False):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        if augment and split != "train":
            raise ValueError("Augmentation is allowed only for training.")

        manifest = json.loads(
            GC10_MANIFEST.read_text(encoding="utf-8")
        )
        self.records = manifest["splits"][split]
        self.class_names = manifest["class_names"]
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import hashlib
        import cv2
        import numpy as np

        record = self.records[index]
        image_path = GC10_ROOT / record["image"]

        raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError(f"Cannot decode: {image_path}")

        digest = hashlib.sha256()
        digest.update(str(raw.shape).encode())
        digest.update(str(raw.dtype).encode())
        digest.update(np.ascontiguousarray(raw).tobytes())
        if digest.hexdigest() != record["image_sha256"]:
            raise ValueError(f"Image changed: {record['image_id']}")

        annotation_path = GC10_ROOT / record["annotation"]
        annotation_hash = hashlib.sha256(
            annotation_path.read_bytes()
        ).hexdigest()
        if annotation_hash != record["annotation_sha256"]:
            raise ValueError(f"Annotation changed: {record['annotation']}")

        if raw.dtype != np.uint8:
            raise ValueError("Expected an 8-bit image.")

        if raw.ndim == 2:
            rgb = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)
        elif raw.ndim == 3 and raw.shape[2] == 3:
            rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError(f"Unsupported image shape: {raw.shape}")

        height, width = rgb.shape[:2]

        boxes = torch.tensor(
            [obj["box_raw_xyxy"] for obj in record["objects"]],
            dtype=torch.float32,
        ).reshape(-1, 4)

        # Explicit coordinate assumption; raw records remain unchanged.
        if not torch.all(boxes[:, :2] >= 1):
            raise ValueError("Coordinates conflict with the VOC assumption.")
        boxes[:, :2] -= 1

        labels = torch.tensor(
            [obj["class_id"] for obj in record["objects"]],
            dtype=torch.int64,
        )

        image = torch.from_numpy(
            np.ascontiguousarray(rgb.transpose(2, 0, 1))
        ).float().div(255.0)

        # Keep full resolution. The detector can resize images later.
        if self.augment and torch.rand(()).item() < 0.5:
            image = image.flip(-1)
            old_x1 = boxes[:, 0].clone()
            old_x2 = boxes[:, 2].clone()
            boxes[:, 0] = width - old_x2
            boxes[:, 2] = width - old_x1

        if not torch.isfinite(boxes).all():
            raise ValueError("Non-finite bounding boxes.")
        if not torch.all(boxes[:, 2:] > boxes[:, :2]):
            raise ValueError("Non-positive bounding-box dimensions.")
        if not (
            torch.all(boxes[:, :2] >= 0)
            and torch.all(boxes[:, 2] <= width)
            and torch.all(boxes[:, 3] <= height)
        ):
            raise ValueError("Bounding box outside image.")

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor(index, dtype=torch.int64),
            "area": (
                (boxes[:, 2] - boxes[:, 0])
                * (boxes[:, 3] - boxes[:, 1])
            ),
            "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
            # Preserve source flags separately; difficult is not iscrowd.
            "difficult": torch.tensor(
                [obj["difficult"] for obj in record["objects"]],
                dtype=torch.int64,
            ),
            "truncated": torch.tensor(
                [obj["truncated"] for obj in record["objects"]],
                dtype=torch.int64,
            ),
        }

        return image, target


def gc10_collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_gc10_loader(split="train", batch_size=2, augment=None):
    if augment is None:
        augment = split == "train"

    return DataLoader(
        GC10DetectionDataset(split, augment=augment),
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=0,
        collate_fn=gc10_collate,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=torch.Generator().manual_seed(42),
    )


def check_gc10_loader():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    torch.manual_seed(42)
    loader = build_gc10_loader()
    images, targets = next(iter(loader))

    fig, axes = plt.subplots(
        len(images), 1,
        figsize=(14, 5 * len(images)),
        squeeze=False,
    )

    print(f"Training samples: {len(loader.dataset)}")
    print(f"Training batches: {len(loader)}")
    print(f"Images in checked batch: {len(images)}")

    for batch_index, (image, target) in enumerate(zip(images, targets)):
        boxes = target["boxes"]
        labels = target["labels"]

        assert image.ndim == 3 and image.shape[0] == 3
        assert image.dtype == torch.float32
        assert torch.isfinite(image).all()
        assert 0 <= image.min().item() <= image.max().item() <= 1
        assert boxes.shape == (len(labels), 4)
        assert boxes.dtype == torch.float32
        assert labels.dtype == torch.int64
        assert torch.all((labels >= 1) & (labels <= 10))

        record = loader.dataset.records[target["image_id"].item()]
        assert len(boxes) == len(record["objects"])
        assert sorted(set(labels.tolist())) == record["labels"]

        # Conversion plus horizontal flip must preserve expected box area.
        expected_areas = torch.tensor([
            (obj["box_raw_xyxy"][2] - obj["box_raw_xyxy"][0] + 1)
            * (obj["box_raw_xyxy"][3] - obj["box_raw_xyxy"][1] + 1)
            for obj in record["objects"]
        ], dtype=torch.float32)
        torch.testing.assert_close(target["area"], expected_areas)

        print(
            f"  Image {batch_index + 1}: {record['image_id']}"
            f" | Shape: {tuple(image.shape)}"
            f" | Boxes: {len(boxes)}"
            f" | Labels: {labels.tolist()}"
        )

        axis = axes[batch_index, 0]
        axis.imshow(image.permute(1, 2, 0).numpy())

        for box, label in zip(boxes.tolist(), labels.tolist()):
            x1, y1, x2, y2 = box
            axis.add_patch(Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                fill=False, edgecolor="yellow", linewidth=2,
            ))
            axis.text(
                x1, y1,
                loader.dataset.class_names[str(label)],
                fontsize=9,
                color="black",
                bbox={"facecolor": "yellow", "alpha": 0.8},
            )

        axis.set_title(record["image_id"])
        axis.axis("off")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = OUTPUT_DIR / f"gc10_loader_check_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    preview_path = output_dir / "transformed_preview.png"

    fig.tight_layout()
    fig.savefig(preview_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    (output_dir / "check.json").write_text(
        json.dumps({
            "training_samples": len(loader.dataset),
            "checked_images": len(images),
            "box_policy": loader.dataset.BOX_POLICY,
            "manifest_sha256": __import__("hashlib").sha256(
                GC10_MANIFEST.read_bytes()
            ).hexdigest(),
            "validation_loaded": False,
            "test_loaded": False,
        }, indent=2),
        encoding="utf-8",
    )

    print("Detection batch checks passed.")
    print(f"Coordinate policy: {loader.dataset.BOX_POLICY}")
    print(f"Preview saved: {preview_path}")
    print("Validation and test samples were not loaded.")


if __name__ == "__main__":
    inspect_gc10_pairing()