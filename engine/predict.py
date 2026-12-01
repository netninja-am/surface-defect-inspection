"""Shared single-image inference and original-coordinate findings."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import torch
from torchvision import transforms

from config import NEU_IMAGES, OUTPUT_DIR
from models.classifier import DefectClassifier


def predict_image(
    image_path,
    checkpoint_path,
    product_profile=None,
    original_filename=None,
):
    image_path = Path(image_path)
    checkpoint_path = Path(checkpoint_path)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    settings = checkpoint["settings"]
    classes = settings["class_order"]
    threshold = float(settings["prediction_threshold"])
    image_size = int(settings["image_size"])

    if len(classes) != 6 or not 0 < threshold < 1:
        raise ValueError("Unexpected checkpoint settings")

    # Match the preprocessing used during validation.
    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=settings["normalization_mean"],
                std=settings["normalization_std"],
            ),
        ]
    )

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_tensor = transform(rgb_image).unsqueeze(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DefectClassifier(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    with torch.inference_mode():
        logits = model(image_tensor.to(device))

        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Model produced non-finite scores")

        scores = torch.sigmoid(logits)[0].cpu().tolist()

    predictions = [
        {
            "class": name,
            "score": float(score),
            "above_threshold": bool(score >= threshold),
        }
        for name, score in zip(classes, scores)
    ]

    selected_labels = [item["class"] for item in predictions if item["above_threshold"]]

    result = {
        "image": str(image_path.resolve()),
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "threshold": threshold,
        "predicted_labels": selected_labels,
        "scores": predictions,
        "scope": "NEU-DET steel-surface image classification",
        "note": (
            "Scores are not calibrated confidence estimates. "
            "This classifier does not locate defects or establish "
            "product acceptance. No selected label does not mean "
            "the product is defect-free."
        ),
    }
    if product_profile is not None:
        result["product_profile"] = product_profile

        result["original_filename"] = (
            Path(original_filename).name if original_filename else Path(image_path).name
        )
    result["inspection_completed_at_utc"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")

    output_dir = OUTPUT_DIR / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"prediction_{timestamp}.json"
    output_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("Image:", image_path.name)
    print("Threshold:", threshold)

    print("\nModel scores:")
    for item in predictions:
        marker = "SELECTED" if item["above_threshold"] else ""
        print(f"  {item['class']:17s}" f" {item['score']:.4f} {marker}")

    print(
        "\nPredicted labels:",
        ", ".join(selected_labels) or "None above threshold",
    )
    print("Result saved:", output_path)

    return result


def predict_kolektor_image(
    image_path,
    checkpoint_path,
    threshold=None,
    original_filename=None,
    product_profile=None,
):
    import json
    from datetime import datetime, timezone
    from pathlib import Path

    import cv2
    import numpy as np
    import torch

    from config import OUTPUT_DIR
    from models.unet import SmallUNet

    image_path = Path(image_path)
    checkpoint_path = Path(checkpoint_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError(f"Cannot read image: {image_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    settings = checkpoint["settings"]

    if settings["model"] != "SmallUNet":
        raise ValueError("Expected a SmallUNet checkpoint.")

    if settings["dataset"] != "KolektorSDD2":
        raise ValueError("Expected a KolektorSDD2 checkpoint.")

    selected_threshold = float(
        settings["threshold"] if threshold is None else threshold
    )
    if not 0 < selected_threshold < 1:
        raise ValueError("Threshold must be between 0 and 1.")

    height = int(settings["height"])
    width = int(settings["width"])
    original_height, original_width = original.shape[:2]

    # Match the training loader: BGR → RGB, resize, then divide by 255.
    rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(
        rgb,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )

    inputs = (
        torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1)))
        .float()
        .div(255.0)
        .unsqueeze(0)
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SmallUNet().to(device)
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.eval()

    with torch.inference_mode():
        logits = model(inputs.to(device))

        if tuple(logits.shape) != (1, 1, height, width):
            raise ValueError("Unexpected model output dimensions.")

        if not torch.isfinite(logits).all():
            raise ValueError("Model produced non-finite values.")

        scores = torch.sigmoid(logits)[0, 0].cpu().numpy()

    model_mask = (scores >= selected_threshold).astype(np.uint8)

    # Restore the binary prediction to the input image's dimensions.
    # This is for display; it does not recover lost spatial detail.
    display_mask = cv2.resize(
        model_mask,
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST,
    )

    overlay = original.copy()
    marked = display_mask.astype(bool)

    # OpenCV uses BGR, so [0, 0, 255] is red.
    overlay[marked] = (0.55 * original[marked] + 0.45 * np.array([0, 0, 255])).astype(
        np.uint8
    )

    now = datetime.now(timezone.utc)
    run_dir = (
        OUTPUT_DIR / "predictions" / f"kolektor_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    model_mask_path = run_dir / "mask_model_resolution.png"
    display_mask_path = run_dir / "mask_original_size.png"
    overlay_path = run_dir / "overlay.png"

    for destination, array in (
        (model_mask_path, model_mask * 255),
        (display_mask_path, display_mask * 255),
        (overlay_path, overlay),
    ):
        if not cv2.imwrite(str(destination), array):
            raise OSError(f"Could not save: {destination}")

    predicted_pixels = int(model_mask.sum())
    predicted_fraction = predicted_pixels / model_mask.size

    result = {
        "original_filename": (
            Path(original_filename).name if original_filename else image_path.name
        ),
        "image": str(image_path.resolve()),
        "inspection_completed_at_utc": now.isoformat(timespec="seconds"),
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "dataset": "KolektorSDD2",
        "task": "Binary surface-defect segmentation",
        "threshold": selected_threshold,
        "threshold_source": (
            "checkpoint_default" if threshold is None else "explicit_override"
        ),
        "original_height_width": [original_height, original_width],
        "model_height_width": [height, width],
        "has_predicted_pixels": predicted_pixels > 0,
        "predicted_pixels_at_model_resolution": predicted_pixels,
        "predicted_image_fraction_at_model_resolution": (predicted_fraction),
        "outputs": {
            "model_resolution_mask": str(model_mask_path.resolve()),
            "original_size_mask": str(display_mask_path.resolve()),
            "overlay": str(overlay_path.resolve()),
        },
        "note": (
            "Red overlay indicates model predictions, not confirmed "
            "damage. Scores are not calibrated confidence estimates. "
            "Predicted image fraction is not physical damage area, "
            "depth, severity, or a product acceptance decision. "
            "An empty mask does not establish a defect-free product."
        ),
    }

    if product_profile is not None:
        result["product_profile"] = product_profile

    result_path = run_dir / "result.json"
    result_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(f"Image: {image_path.name}")
    print(f"Threshold: {selected_threshold:.2f}")
    print(f"Predicted pixels: {predicted_pixels}")
    print("Predicted image fraction at model resolution: " f"{predicted_fraction:.4%}")
    print(f"Overlay: {overlay_path}")
    print(f"Result: {result_path}")
    print("No annotation was loaded. No accuracy was calculated.")

    return result


def predict_severstal_image(
    image_path,
    checkpoint_path,
    original_filename=None,
):
    import hashlib
    import json
    from datetime import datetime, timezone
    from pathlib import Path
    from uuid import uuid4

    import cv2
    import numpy as np
    import torch

    from config import OUTPUT_DIR
    from models.classifier import SeverstalClassifier

    image_path = Path(image_path)
    checkpoint_path = Path(checkpoint_path)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    settings = checkpoint["settings"]

    if (
        settings["dataset"] != "Severstal"
        or settings["model"] != "resnet18"
        or settings["task"] != "multi_label_classification"
        or settings["class_order"] != [1, 2, 3, 4]
    ):
        raise ValueError("Unexpected checkpoint type or class order.")

    height = int(settings["image_height"])
    width = int(settings["image_width"])
    threshold = float(settings["threshold"])

    if height <= 0 or width <= 0:
        raise ValueError("Invalid checkpoint image size.")
    if not 0 < threshold < 1:
        raise ValueError("Invalid checkpoint threshold.")

    mean = np.asarray(settings["normalization_mean"], dtype=np.float32)
    std = np.asarray(settings["normalization_std"], dtype=np.float32)

    if (
        mean.shape != (3,)
        or std.shape != (3,)
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or np.any(std <= 0)
    ):
        raise ValueError("Invalid checkpoint normalization.")

    image_bytes = image_path.read_bytes()
    bgr = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if bgr is None:
        raise ValueError(f"Cannot decode: {image_path}")

    original_height, original_width = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(
        rgb,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )

    normalized = resized.astype(np.float32) / 255.0
    normalized = (normalized - mean) / std

    image_tensor = torch.from_numpy(
        np.ascontiguousarray(normalized.transpose(2, 0, 1))
    ).unsqueeze(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SeverstalClassifier(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()

    with torch.no_grad():
        logits = model(image_tensor.to(device))
        if logits.shape != (1, 4):
            raise ValueError(f"Unexpected output shape: {logits.shape}")
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite model outputs.")

        scores = torch.sigmoid(logits)[0].cpu().tolist()

    class_order = settings["class_order"]
    selected = [
        class_id for class_id, score in zip(class_order, scores) if score >= threshold
    ]

    # Hash the checkpoint for traceable prediction records.
    checkpoint_digest = hashlib.sha256()
    with checkpoint_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checkpoint_digest.update(chunk)

    now = datetime.now(timezone.utc)
    run_name = f"severstal_{now.strftime('%Y%m%d_%H%M%S_%f')}" f"_{uuid4().hex[:8]}"
    output_dir = OUTPUT_DIR / "predictions" / run_name
    output_dir.mkdir(parents=True, exist_ok=False)

    result = {
        "inspection_completed_at_utc": now.isoformat(),
        "original_filename": original_filename or image_path.name,
        "image": str(image_path.resolve()),
        "image_file_sha256": hashlib.sha256(image_bytes).hexdigest(),
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": checkpoint_digest.hexdigest(),
        "checkpoint_epoch": checkpoint["epoch"],
        "training_manifest_sha256": settings["manifest_sha256"],
        "dataset": "Severstal",
        "task": "multi_label_classification",
        "class_order": class_order,
        "threshold": threshold,
        "scores": {
            str(class_id): float(score) for class_id, score in zip(class_order, scores)
        },
        "predicted_labels": selected,
        "original_height_width": [original_height, original_width],
        "model_height_width": [height, width],
        "interpretation": (
            "Predicted Severstal class IDs at the saved threshold. "
            "Scores are not calibrated confidence estimates. "
            "An empty prediction does not certify a defect-free product. "
            "This classifier does not locate defects or assess repair needs."
        ),
        "annotations_loaded": False,
        "accuracy_calculated": False,
    }

    result_path = output_dir / "result.json"
    result_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(f"Image: {result['original_filename']}")
    print(f"Threshold: {threshold:.2f}")

    for class_id, score in zip(class_order, scores):
        marker = " SELECTED" if class_id in selected else ""
        print(f"  Class {class_id}: {score:.6f}{marker}")

    print(f"Predicted labels: {selected or 'none above threshold'}")
    print(f"Result saved: {result_path}")
    print("No annotations were loaded. No accuracy was calculated.")

    return result


def predict_gc10_image(
    image_path,
    checkpoint_path,
    threshold=0.5,
    original_filename=None,
):
    """Predict GC10 defect boxes without loading annotations."""
    import hashlib
    import json
    from datetime import datetime, timezone
    from pathlib import Path
    from uuid import uuid4

    import cv2
    import numpy as np
    import torch

    from config import OUTPUT_DIR
    from models.detectors import build_gc10_detector, GC10_CLASSES

    image_path = Path(image_path)
    checkpoint_path = Path(checkpoint_path)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not 0 < threshold <= 1:
        raise ValueError("Threshold must be greater than 0 and at most 1.")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    settings = checkpoint["settings"]

    if (
        settings["dataset"] != "GC10-DET"
        or settings["model"] != "fasterrcnn_mobilenet_v3_large_fpn"
        or settings["class_order"] != list(range(1, 11))
        or settings["class_names"] != list(GC10_CLASSES)
    ):
        raise ValueError("Unexpected checkpoint or class order.")

    candidate_threshold = settings["evaluation_score_threshold"]
    if threshold < candidate_threshold:
        raise ValueError(f"Display threshold must be at least {candidate_threshold}.")

    image_bytes = image_path.read_bytes()
    bgr = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if bgr is None:
        raise ValueError(f"Cannot decode image: {image_path}")

    height, width = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Detector performs its own resizing and normalization.
    image = (
        torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255.0)
    )

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Match training architecture, including normalization layers.
    model = build_gc10_detector(pretrained=True)
    model.transform.min_size = tuple(settings["min_size"])
    model.transform.max_size = settings["max_size"]
    model.transform.image_mean = settings["normalization_mean"]
    model.transform.image_std = settings["normalization_std"]

    model.roi_heads.score_thresh = candidate_threshold
    model.roi_heads.nms_thresh = settings["nms_threshold"]
    model.roi_heads.detections_per_img = settings["max_detections_per_image"]

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()

    with torch.inference_mode():
        prediction = model([image.to(device)])[0]

    boxes = prediction["boxes"].cpu()
    scores = prediction["scores"].cpu()
    labels = prediction["labels"].cpu()

    if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
        raise RuntimeError("Non-finite detector outputs.")

    keep = scores >= threshold
    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]

    # Fixed BGR colors, one for each class.
    colors = [
        (180, 119, 31),
        (14, 127, 255),
        (44, 160, 44),
        (40, 39, 214),
        (189, 103, 148),
        (75, 86, 140),
        (194, 119, 227),
        (127, 127, 127),
        (34, 189, 188),
        (207, 190, 23),
    ]

    overlay = bgr.copy()
    detections = []

    for box, score, label in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
        class_id = int(label)

        if not 1 <= class_id <= 10:
            raise RuntimeError("Predicted class outside 1–10.")

        x1, y1, x2, y2 = map(float, box)
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise RuntimeError(f"Invalid predicted box: {box}")

        class_name = GC10_CLASSES[class_id - 1]
        detections.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "score": float(score),
                "box_xyxy": [x1, y1, x2, y2],
            }
        )

        color = colors[class_id - 1]
        left = min(width - 1, max(0, int(x1)))
        top = min(height - 1, max(0, int(y1)))
        right = min(width - 1, max(0, int(np.ceil(x2)) - 1))
        bottom = min(height - 1, max(0, int(np.ceil(y2)) - 1))

        cv2.rectangle(overlay, (left, top), (right, bottom), color, 2)

        text = f"{class_name} {score:.3f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 1
        padding = 4

        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )

        # Move labels left when boxes touch the right image edge.
        text_x = max(
            padding,
            min(left, width - text_width - padding - 1),
        )

        # Prefer above the box; otherwise place inside/below its top.
        text_y = top - 8
        if text_y - text_height - padding < 0:
            text_y = top + text_height + padding + 2

        text_y = max(
            text_height + padding,
            min(text_y, height - baseline - padding - 1),
        )

        cv2.rectangle(
            overlay,
            (text_x - padding, text_y - text_height - padding),
            (
                min(width - 1, text_x + text_width + padding),
                min(height - 1, text_y + baseline + padding),
            ),
            color,
            thickness=-1,
        )

        cv2.putText(
            overlay,
            text,
            (text_x, text_y),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    now = datetime.now(timezone.utc)
    output_dir = (
        OUTPUT_DIR
        / "predictions"
        / (f"gc10_{now.strftime('%Y%m%d_%H%M%S_%f')}" f"_{uuid4().hex[:8]}")
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    overlay_path = output_dir / "overlay.png"
    result_path = output_dir / "result.json"

    success, encoded = cv2.imencode(".png", overlay)
    if not success:
        raise RuntimeError("Could not encode prediction overlay.")
    overlay_path.write_bytes(encoded.tobytes())

    result = {
        "dataset": "GC10-DET",
        "task": "object_detection",
        "created_at_utc": now.isoformat(),
        "image_filename": original_filename or image_path.name,
        "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
        "image_width": width,
        "image_height": height,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "checkpoint_epoch": checkpoint["epoch"],
        "threshold": float(threshold),
        "candidate_score_threshold": float(candidate_threshold),
        "coordinate_format": ("zero-based xyxy in original image coordinates"),
        "detections": detections,
        "detection_count": len(detections),
        "predicted_labels": sorted({item["class_id"] for item in detections}),
        "overlay_path": str(overlay_path.resolve()),
        "result_path": str(result_path.resolve()),
        "scope_note": (
            "Experimental GC10-DET defect detection. "
            "Scores are not calibrated probabilities. "
            "No detections does not establish a defect-free surface."
        ),
        "annotations_loaded": False,
        "accuracy_calculated": False,
    }

    result_path.write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(f"Image: {result['image_filename']}")
    print(f"Display threshold: {threshold:.2f}")
    print(f"Detected boxes: {len(detections)}")

    for item in detections:
        print(
            f"  {item['class_name']:16s}"
            f" | Score: {item['score']:.4f}"
            f" | Box: {item['box_xyxy']}"
        )

    print(f"Overlay: {overlay_path}")
    print(f"Result: {result_path}")
    print("No annotations were loaded. No accuracy was calculated.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--image-id")

    args = parser.parse_args()

    if args.image_id:
        matches = [
            path
            for path in NEU_IMAGES.iterdir()
            if path.stem == args.image_id
            and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]

        if len(matches) != 1:
            parser.error(
                f"Expected one image for '{args.image_id}', " f"found {len(matches)}"
            )

        image_path = matches[0]
    else:
        image_path = args.image

    predict_image(image_path, args.checkpoint)


def predict_mvtec_carpet_image(image_path, checkpoint_path, original_filename=None):
    """Preserve the existing carpet prediction API."""
    return predict_mvtec_patch_memory_image(
        image_path, checkpoint_path, "carpet", original_filename=original_filename
    )


def predict_mvtec_patch_memory_image(
    image_path, checkpoint_path, category, original_filename=None
):
    """Category-specific anomaly decision and uncalibrated heatmap."""
    import hashlib
    import math
    from uuid import uuid4
    import numpy as np
    from models.patch_memory import PatchFeatureExtractor, score_patch_features

    expected_hashes = {
        "carpet": "c971474c76af220bbebc46e65f33348b0d230cb967cd0801389cdedf1981adf1",
        "tile": "faa6c6f88deb0bf549885f0dedda9c9c79db9ad9496b2701db93ae4d2f4765b4",
    }
    if category not in expected_hashes:
        raise ValueError(f"Unsupported anomaly category: {category}")
    image_path, checkpoint_path = Path(image_path), Path(checkpoint_path)
    checkpoint_bytes = checkpoint_path.read_bytes()
    digest = hashlib.sha256(checkpoint_bytes).hexdigest()
    if digest != expected_hashes[category]:
        raise ValueError(
            f"{category.title()} checkpoint differs from the evaluated model."
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    if (
        settings["category"] != category
        or settings["model"] != "ResNet18PatchMemory"
        or settings["image_size"] != 256
        or settings["decision_rule"] != "score > image_threshold"
    ):
        raise ValueError(f"Unsupported {category} checkpoint settings.")
    threshold = float(checkpoint["image_threshold"])
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("Invalid saved threshold.")

    image_bytes = image_path.read_bytes()
    raw = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint8:
        raise ValueError(f"Please upload an 8-bit {category} image.")
    if raw.ndim == 2:
        rgb = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)
    elif raw.ndim == 3 and raw.shape[2] == 3:
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError("Use an RGB or grayscale image without transparency.")
    height, width = rgb.shape[:2]
    resized = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    tensor = (
        torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1)))
        .float()
        .div(255)
        .unsqueeze(0)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = PatchFeatureExtractor(pretrained=False)
    extractor.load_state_dict(checkpoint["extractor_state_dict"], strict=True)
    extractor.to(device).eval()
    memory = checkpoint["memory_bank"].to(device)
    old_flags = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
    )
    try:
        torch.backends.cuda.matmul.allow_tf32 = settings["tf32"]
        torch.backends.cudnn.allow_tf32 = settings["tf32"]
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        with torch.inference_mode():
            maps, scores = score_patch_features(extractor(tensor.to(device)), memory)
        score = float(scores[0].item())
        native_map = maps[0].cpu().numpy()
    finally:
        (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
        ) = old_flags
    if not math.isfinite(score) or not np.isfinite(native_map).all():
        raise RuntimeError("Non-finite anomaly result.")
    anomalous = score > threshold
    # Fixed display scale across uploads; not a pixel decision threshold.
    display_max = 2 * threshold
    full_map = cv2.resize(native_map, (width, height), interpolation=cv2.INTER_LINEAR)
    intensity = np.round(np.clip(full_map / display_max, 0, 1) * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(intensity, cv2.COLORMAP_INFERNO)
    overlay = cv2.addWeighted(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.6, heatmap, 0.4, 0
    )
    now = datetime.now(timezone.utc)
    output = (
        OUTPUT_DIR
        / "predictions"
        / f"mvtec_{category}_{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}"
    )
    output.mkdir(parents=True, exist_ok=False)
    for name, array in (("heatmap", heatmap), ("overlay", overlay)):
        ok, encoded = cv2.imencode(".png", array)
        if not ok:
            raise RuntimeError("Cannot encode heatmap.")
        (output / f"{name}.png").write_bytes(encoded.tobytes())
    np.save(output / "native_anomaly_map.npy", native_map, allow_pickle=False)
    result = {
        "dataset": "MVTec AD",
        "category": category,
        "task": "anomaly_detection",
        "model": "ResNet18PatchMemory",
        "created_at_utc": now.isoformat(),
        "original_filename": original_filename or image_path.name,
        "image_filename": original_filename or image_path.name,
        "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
        "image_width": width,
        "image_height": height,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": digest,
        "manifest_sha256": settings["manifest_sha256"],
        "anomaly_score": score,
        "threshold": threshold,
        "is_anomaly": anomalous,
        "decision_rule": "score > threshold",
        "predicted_labels": ["anomaly"] if anomalous else [],
        "status": "Anomaly flagged" if anomalous else "No anomaly flagged",
        "score_definition": "Maximum nearest-memory Euclidean patch distance",
        "heatmap_scale": {"minimum": 0.0, "maximum": display_max, "clipped": True},
        "native_map_shape": list(native_map.shape),
        "outputs": {
            name: str((output / filename).resolve())
            for name, filename in (
                ("overlay", "overlay.png"),
                ("heatmap", "heatmap.png"),
                ("native_anomaly_map", "native_anomaly_map.npy"),
            )
        },
        "overlay_path": str((output / "overlay.png").resolve()),
        "result_path": str((output / "result.json").resolve()),
        "scope_note": f"{category.title()} prototype only. Scores are not probabilities. Heatmaps show relative feature distance, not validated defect masks or damaged area. No anomaly flagged does not establish a defect-free product.",
        "pixel_threshold_calibrated": False,
        "annotations_loaded": False,
    }
    (output / "result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    return result


def predict_severstal_segmentation_image(
    image_path, checkpoint_path, original_filename=None
):
    """Four independent masks at the validated full image resolution."""
    import hashlib
    import numpy as np
    from uuid import uuid4
    from models.unet import SmallUNet

    image_path, checkpoint_path = Path(image_path), Path(checkpoint_path)
    checkpoint_bytes = checkpoint_path.read_bytes()
    digest = hashlib.sha256(checkpoint_bytes).hexdigest()
    if digest != "921e8524813bc7ca3f29d19ce34015a4c18f956f15b85ae109e5f14297b1931f":
        raise ValueError("Segmentation checkpoint differs from the evaluated model.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    expected = {
        "dataset": "Severstal",
        "task": "segmentation",
        "model": "SmallUNet",
        "out_channels": 4,
        "class_order": [1, 2, 3, 4],
        "height": 256,
        "width": 1600,
        "threshold": 0.5,
        "preprocessing": "RGB float32 / 255; full resolution; no normalization",
    }
    if any(settings.get(key) != value for key, value in expected.items()):
        raise ValueError("Unsupported segmentation checkpoint settings.")

    image_bytes = image_path.read_bytes()
    raw = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint8:
        raise ValueError("Upload an 8-bit image.")
    if raw.ndim == 2:
        rgb = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)
    elif raw.ndim == 3 and raw.shape[2] == 3:
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError("Use an RGB or grayscale image without transparency.")
    if rgb.shape[:2] != (256, 1600):
        raise ValueError(
            "This segmentation profile requires an image 1600 pixels wide "
            "and 256 pixels high, matching the validated full-resolution input."
        )
    tensor = (
        torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        .float()
        .div(255)
        .unsqueeze(0)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallUNet(out_channels=4)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    with torch.inference_mode():
        logits = model(tensor.to(device))
        if tuple(logits.shape) != (1, 4, 256, 1600) or not torch.isfinite(logits).all():
            raise RuntimeError("Invalid segmentation output.")
        scores = logits.sigmoid()[0].cpu().numpy()
    threshold = float(settings["threshold"])
    masks = scores >= threshold
    union = masks.any(axis=0)
    # RGB colours; overlapping classes retain separate masks.
    colours = np.array(
        [[230, 55, 55], [40, 180, 80], [45, 115, 230], [245, 185, 35]],
        dtype=np.float32,
    )
    counts = masks.sum(axis=0)
    colour_map = np.einsum("chw,cd->hwd", masks.astype(np.float32), colours)
    colour_map /= np.maximum(counts[..., None], 1)
    overlay = rgb.copy()
    overlay[union] = np.round(0.55 * rgb[union] + 0.45 * colour_map[union]).astype(
        np.uint8
    )

    now = datetime.now(timezone.utc)
    output = (
        OUTPUT_DIR
        / "predictions"
        / (f"severstal_segmentation_{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}")
    )
    output.mkdir(parents=True, exist_ok=False)

    def save_png(name, array):
        ok, encoded = cv2.imencode(".png", array)
        if not ok:
            raise RuntimeError(f"Cannot encode {name}.")
        path = output / name
        path.write_bytes(encoded.tobytes())
        return str(path.resolve())

    outputs = {
        "overlay": save_png("overlay.png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)),
        "union_mask": save_png("union_mask.png", union.astype(np.uint8) * 255),
    }
    per_class = []
    for index, class_id in enumerate(settings["class_order"]):
        outputs[f"class_{class_id}_mask"] = save_png(
            f"class_{class_id}_mask.png", masks[index].astype(np.uint8) * 255
        )
        per_class.append(
            {
                "class_id": class_id,
                "predicted_pixels": int(masks[index].sum()),
                "predicted_image_fraction": float(masks[index].mean()),
                "colour_rgb": colours[index].astype(int).tolist(),
            }
        )
    arrays_path = output / "segmentation_arrays.npz"
    np.savez_compressed(
        arrays_path,
        scores=scores,
        masks=masks,
        class_order=np.array(settings["class_order"], dtype=np.int64),
    )
    outputs["arrays"] = str(arrays_path.resolve())
    result = {
        "dataset": "Severstal",
        "task": "segmentation",
        "model": "SmallUNet",
        "created_at_utc": now.isoformat(),
        "original_filename": original_filename or image_path.name,
        "image_filename": original_filename or image_path.name,
        "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
        "image_width": 1600,
        "image_height": 256,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": digest,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "manifest_sha256": settings["manifest_sha256"],
        "class_order": settings["class_order"],
        "threshold": threshold,
        "decision_rule": "sigmoid(logit) >= threshold independently for each class",
        "predicted_labels": [r["class_id"] for r in per_class if r["predicted_pixels"]],
        "per_class": per_class,
        "predicted_union_pixels": int(union.sum()),
        "predicted_union_image_fraction": float(union.mean()),
        "overlap_pixels": int((counts > 1).sum()),
        "outputs": outputs,
        "overlay_path": outputs["overlay"],
        "result_path": str((output / "result.json").resolve()),
        "scope_note": (
            "Experimental steel segmentation. Validation macro Dice: 0.4068; "
            "macro IoU: 0.2710. Class numbers follow dataset annotations. "
            "Coverage describes predicted image pixels, not physical damage, "
            "severity, or product acceptance. Empty masks do not establish "
            "a defect-free surface."
        ),
    }
    (output / "result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    return result


def predict_neu_detection_image(
    image_path,
    checkpoint_path,
    threshold=0.5,
    original_filename=None,
):
    """Predict NEU defect boxes without loading annotations."""
    import hashlib
    import json
    from datetime import datetime, timezone
    from pathlib import Path
    from uuid import uuid4

    import cv2
    import numpy as np
    import torch

    from config import OUTPUT_DIR
    from models.detectors import build_neu_retinanet
    from config import NEU_CLASSES

    image_path = Path(image_path)
    checkpoint_path = Path(checkpoint_path)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not 0 < threshold <= 1:
        raise ValueError("Threshold must be greater than 0 and at most 1.")

    expected_sha256 = "80089355d4b0afb26cfb4331079590c8a0494d097284f30774139f06dcbafe0f"
    if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("NEU checkpoint differs from the evaluated model.")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    settings = checkpoint["settings"]

    if (
        settings["dataset"] != "NEU-DET"
        or settings["model"] != "retinanet_resnet50_fpn_v2"
        or settings["class_order"] != list(NEU_CLASSES)
        or settings["num_classes"] != 7
    ):
        raise ValueError("Unexpected checkpoint or class order.")

    candidate_threshold = settings["score_threshold_for_ap"]
    if threshold < candidate_threshold:
        raise ValueError(f"Display threshold must be at least {candidate_threshold}.")

    image_bytes = image_path.read_bytes()
    bgr = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if bgr is None:
        raise ValueError(f"Cannot decode image: {image_path}")

    height, width = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Detector performs its own resizing and normalization.
    image = (
        torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255.0)
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_neu_retinanet(pretrained=False)
    model.transform.min_size = (settings["min_size"],)
    model.transform.max_size = settings["max_size"]
    model.score_thresh = candidate_threshold
    model.nms_thresh = settings["nms_threshold"]
    model.detections_per_img = settings["detections_per_image"]
    model.topk_candidates = settings["topk_candidates"]
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    previous = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
    )
    try:
        torch.backends.cuda.matmul.allow_tf32 = settings["tf32"]
        torch.backends.cudnn.allow_tf32 = settings["tf32"]
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        with torch.inference_mode():
            prediction = model([image.to(device)])[0]
    finally:
        (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
        ) = previous

    boxes = prediction["boxes"].cpu()
    scores = prediction["scores"].cpu()
    labels = prediction["labels"].cpu()

    if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
        raise RuntimeError("Non-finite detector outputs.")

    if not ((labels >= 0) & (labels <= 6)).all():
        raise RuntimeError("Invalid NEU detector class ID.")
    keep = (scores >= threshold) & (labels > 0)
    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]

    # Fixed BGR colors, one for each class.
    colors = [
        (180, 119, 31),
        (14, 127, 255),
        (44, 160, 44),
        (40, 39, 214),
        (189, 103, 148),
        (75, 86, 140),
        (194, 119, 227),
        (127, 127, 127),
        (34, 189, 188),
        (207, 190, 23),
    ]

    overlay = bgr.copy()
    detections = []

    for box, score, label in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
        class_id = int(label)

        if not 1 <= class_id <= 6:
            raise RuntimeError("Predicted class outside 1–6.")

        x1, y1, x2, y2 = map(float, box)
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise RuntimeError(f"Invalid predicted box: {box}")

        class_name = NEU_CLASSES[class_id - 1]
        detections.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "score": float(score),
                "box_xyxy": [x1, y1, x2, y2],
            }
        )

        color = colors[class_id - 1]
        left = min(width - 1, max(0, int(x1)))
        top = min(height - 1, max(0, int(y1)))
        right = min(width - 1, max(0, int(np.ceil(x2)) - 1))
        bottom = min(height - 1, max(0, int(np.ceil(y2)) - 1))

        cv2.rectangle(overlay, (left, top), (right, bottom), color, 2)

        text = f"{class_name} {score:.3f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = min(0.6, max(0.25, width / 600))
        thickness = 1
        padding = 4

        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )

        # Move labels left when boxes touch the right image edge.
        text_x = max(
            padding,
            min(left, width - text_width - padding - 1),
        )

        # Prefer above the box; otherwise place inside/below its top.
        text_y = top - 8
        if text_y - text_height - padding < 0:
            text_y = top + text_height + padding + 2

        text_y = max(
            text_height + padding,
            min(text_y, height - baseline - padding - 1),
        )

        cv2.rectangle(
            overlay,
            (text_x - padding, text_y - text_height - padding),
            (
                min(width - 1, text_x + text_width + padding),
                min(height - 1, text_y + baseline + padding),
            ),
            color,
            thickness=-1,
        )

        cv2.putText(
            overlay,
            text,
            (text_x, text_y),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    now = datetime.now(timezone.utc)
    output_dir = (
        OUTPUT_DIR
        / "predictions"
        / (f"neu_retinanet_{now.strftime('%Y%m%d_%H%M%S_%f')}" f"_{uuid4().hex[:8]}")
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    overlay_path = output_dir / "overlay.png"
    result_path = output_dir / "result.json"

    success, encoded = cv2.imencode(".png", overlay)
    if not success:
        raise RuntimeError("Could not encode prediction overlay.")
    overlay_path.write_bytes(encoded.tobytes())

    result = {
        "dataset": "NEU-DET",
        "model": "retinanet_resnet50_fpn_v2",
        "original_filename": original_filename or image_path.name,
        "manifest_sha256": settings["manifest_sha256"],
        "display_threshold_calibrated": False,
        "task": "object_detection",
        "created_at_utc": now.isoformat(),
        "image_filename": original_filename or image_path.name,
        "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
        "image_width": width,
        "image_height": height,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "checkpoint_epoch": checkpoint["epoch"],
        "threshold": float(threshold),
        "candidate_score_threshold": float(candidate_threshold),
        "coordinate_format": ("zero-based xyxy in original image coordinates"),
        "detections": detections,
        "detection_count": len(detections),
        "predicted_labels": sorted({item["class_id"] for item in detections}),
        "overlay_path": str(overlay_path.resolve()),
        "result_path": str(result_path.resolve()),
        "scope_note": (
            "Experimental NEU-DET steel defect detection. Camera conditions are unvalidated. "
            "Scores are not calibrated probabilities. "
            "No detections does not establish a defect-free surface."
        ),
        "annotations_loaded": False,
        "accuracy_calculated": False,
    }

    result_path.write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(f"Image: {result['image_filename']}")
    print(f"Display threshold: {threshold:.2f}")
    print(f"Detected boxes: {len(detections)}")

    for item in detections:
        print(
            f"  {item['class_name']:16s}"
            f" | Score: {item['score']:.4f}"
            f" | Box: {item['box_xyxy']}"
        )

    print(f"Overlay: {overlay_path}")
    print(f"Result: {result_path}")
    print("No annotations were loaded. No accuracy was calculated.")
    return result
