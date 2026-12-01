"""Held-out evaluation and task-specific metrics: F1, mAP, Dice/IoU and anomaly scores."""

import argparse
import csv
import hashlib
import json
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import (
    f1_score,
    multilabel_confusion_matrix,
    precision_recall_fscore_support,
)
from torchvision import transforms

from config import NEU_CLASSES, SPLIT_MANIFEST
from datasets.neu_det import build_loader
from models.classifier import DefectClassifier


def save_error_preview(dataset, error_rows, output_path):
    if not error_rows:
        return

    # Show up to 12 images with the most incorrect label decisions.
    examples = sorted(
        error_rows,
        key=lambda row: -row["wrong_label_count"],
    )[:12]

    columns = 3
    rows = (len(examples) + columns - 1) // columns

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(15, 5 * rows),
        squeeze=False,
    )

    for axis in axes.flat:
        axis.axis("off")

    for axis, row in zip(axes.flat, examples):
        raw_index = dataset.index_by_id[row["image_id"]]
        sample = dataset.raw_dataset[raw_index]

        rgb_image = cv2.cvtColor(
            sample["image"],
            cv2.COLOR_BGR2RGB,
        )

        axis.imshow(rgb_image)

        title = (
            f"{row['image_id']}\n"
            f"True: {row['true_labels']}\n"
            f"Predicted: {row['predicted_labels']}\n"
            f"Missed: {row['missed_labels']}\n"
            f"Extra: {row['extra_labels']}"
        )

        wrapped_title = "\n".join(
            textwrap.fill(line, width=48) for line in title.splitlines()
        )

        axis.set_title(wrapped_title, fontsize=9)

    figure.suptitle(
        "Validation errors — image-level classification",
        fontsize=15,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def evaluate_validation(checkpoint_path):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    settings = checkpoint["settings"]

    if settings["class_order"] != list(NEU_CLASSES):
        raise ValueError("Checkpoint class order differs from config")

    current_split_hash = hashlib.sha256(SPLIT_MANIFEST.read_bytes()).hexdigest()

    if current_split_hash != settings["split_sha256"]:
        raise ValueError("The split manifest differs from the training run.")

    threshold = float(settings["prediction_threshold"])

    if not 0 < threshold < 1:
        raise ValueError("Invalid saved prediction threshold")

    # Explicitly load validation only.
    loader = build_loader("val")
    dataset = loader.dataset

    if len(dataset) != settings["val_images"]:
        raise ValueError("Validation sample count has changed")

    # Reconstruct the original validation preprocessing.
    image_size = int(settings["image_size"])

    dataset.transform = transforms.Compose(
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

    # No new pretrained download: load our trained weights instead.
    model = DefectClassifier(pretrained=False)
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.to(device)
    model.eval()

    criterion = torch.nn.BCEWithLogitsLoss()

    targets_list = []
    probability_list = []
    total_loss = 0.0
    sample_count = 0

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, targets)

            if not torch.isfinite(logits).all().item():
                raise RuntimeError("Non-finite model outputs")

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite validation loss")

            total_loss += loss.item() * images.shape[0]
            sample_count += images.shape[0]

            targets_list.append(targets.cpu())
            probability_list.append(torch.sigmoid(logits).cpu())

    y_true = torch.cat(targets_list).numpy().astype(int)
    probabilities = torch.cat(probability_list).numpy()
    y_pred = (probabilities >= threshold).astype(int)

    if sample_count != len(dataset.records):
        raise ValueError("Prediction count does not match manifest")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        average=None,
        zero_division=0,
    )

    matrices = multilabel_confusion_matrix(y_true, y_pred)

    per_class = {}

    for index, name in enumerate(NEU_CLASSES):
        tn, fp, fn, tp = matrices[index].ravel()

        per_class[name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "true_positive": int(tp),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_negative": int(tn),
        }

    def label_text(indices):
        names = [NEU_CLASSES[index] for index in indices]
        return " | ".join(names) if names else "(none)"

    prediction_rows = []
    error_rows = []

    # Validation loader uses shuffle=False, preserving manifest order.
    for index, record in enumerate(dataset.records):
        missed = np.flatnonzero((y_true[index] == 1) & (y_pred[index] == 0))
        extra = np.flatnonzero((y_true[index] == 0) & (y_pred[index] == 1))

        row = {
            "image_id": record["image_id"],
            "true_labels": label_text(np.flatnonzero(y_true[index])),
            "predicted_labels": label_text(np.flatnonzero(y_pred[index])),
            "missed_labels": label_text(missed),
            "extra_labels": label_text(extra),
            "wrong_label_count": int(len(missed) + len(extra)),
        }

        for class_index, name in enumerate(NEU_CLASSES):
            row[f"score_{name}"] = float(probabilities[index, class_index])

        prediction_rows.append(row)

        if row["wrong_label_count"] > 0:
            error_rows.append(row)

    metrics = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "split": "val",
        "split_sha256": current_split_hash,
        "threshold": threshold,
        "images": sample_count,
        "loss": total_loss / sample_count,
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "micro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="micro",
                zero_division=0,
            )
        ),
        "exact_match_ratio": float(np.mean(np.all(y_true == y_pred, axis=1))),
        "images_with_any_label_error": len(error_rows),
        "per_class": per_class,
        "test_evaluated": False,
    }

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")

    output_dir = checkpoint_path.parent / f"validation_analysis_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    for filename, rows in (
        ("predictions.csv", prediction_rows),
        ("errors.csv", error_rows),
    ):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(prediction_rows[0]),
            )
            writer.writeheader()
            writer.writerows(rows)

    save_error_preview(
        dataset,
        error_rows,
        output_dir / "validation_errors.png",
    )

    print("Device:", device)
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Validation images:", sample_count)
    print("Threshold:", threshold)
    print(f"Validation loss: {metrics['loss']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Micro-F1: {metrics['micro_f1']:.4f}")
    print(f"Exact-match ratio: {metrics['exact_match_ratio']:.4f}")
    print("Images with any label error:", len(error_rows))

    print("\nPer-class results:")
    for name, values in per_class.items():
        print(
            f"{name:17s}"
            f" Precision={values['precision']:.4f}"
            f" Recall={values['recall']:.4f}"
            f" F1={values['f1']:.4f}"
            f" FP={values['false_positive']}"
            f" FN={values['false_negative']}"
        )

    saved_loss = checkpoint["validation_metrics"]["loss"]

    if abs(metrics["loss"] - saved_loss) > 1e-4:
        print(
            "\nCHECK: validation loss differs from the saved run. "
            "Review preprocessing, data and software changes."
        )

    print("\nTest split was not evaluated.")
    print("Results saved:", output_dir)


def analyze_kolektor_validation(checkpoint_path):
    import csv
    import hashlib
    import json
    from datetime import datetime, timezone
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    from datasets.kolektor_sdd2 import (
        build_segmentation_loader,
        KSDD2_MANIFEST,
        SEG_HEIGHT,
        SEG_WIDTH,
    )
    from models.unet import SmallUNet

    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    settings = checkpoint["settings"]

    current_hash = hashlib.sha256(KSDD2_MANIFEST.read_bytes()).hexdigest()

    if settings["manifest_sha256"] != current_hash:
        raise ValueError("Split manifest differs from the training run.")

    if settings["model"] != "SmallUNet":
        raise ValueError("This checkpoint is not a SmallUNet.")

    if (settings["height"], settings["width"]) != (SEG_HEIGHT, SEG_WIDTH):
        raise ValueError("Loader resolution differs from the checkpoint.")

    threshold = float(settings["threshold"])
    loader = build_segmentation_loader("val", augment=False)

    if len(loader.dataset) != settings["validation_images"]:
        raise ValueError("Validation image count differs from training.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    rows = []
    offset = 0

    with torch.inference_mode():
        for images, masks in loader:
            logits = model(images.to(device))

            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite model output.")

            predictions = (torch.sigmoid(logits) >= threshold).cpu()
            truth = masks.bool()

            for index in range(images.size(0)):
                record = loader.dataset.records[offset]
                predicted = predictions[index, 0]
                actual = truth[index, 0]

                tp = int((predicted & actual).sum().item())
                fp = int((predicted & ~actual).sum().item())
                fn = int((~predicted & actual).sum().item())

                actual_area = int(actual.sum().item())
                predicted_area = int(predicted.sum().item())
                has_defect = actual_area > 0

                # Defect-free images are assessed separately using FP area.
                dice = 2 * tp / (2 * tp + fp + fn) if has_defect else None
                iou = tp / (tp + fp + fn) if has_defect else None

                rows.append(
                    {
                        "dataset_index": offset,
                        "image_id": record["image_id"],
                        "has_defect": has_defect,
                        "true_defect_pixels": actual_area,
                        "predicted_defect_pixels": predicted_area,
                        "tp_pixels": tp,
                        "fp_pixels": fp,
                        "fn_pixels": fn,
                        "dice_on_defective_image": dice,
                        "iou_on_defective_image": iou,
                        "fp_fraction_of_image": fp / actual.numel(),
                    }
                )
                offset += 1

    assert offset == len(loader.dataset)

    positives = [row for row in rows if row["has_defect"]]
    negatives = [row for row in rows if not row["has_defect"]]

    tp = sum(row["tp_pixels"] for row in rows)
    fp = sum(row["fp_pixels"] for row in rows)
    fn = sum(row["fn_pixels"] for row in rows)

    global_dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    global_iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0

    saved_dice = checkpoint["validation_metrics"]["global_dice"]
    reproduced = abs(global_dice - saved_dice) <= 1e-4

    summary = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": checkpoint["epoch"],
        "threshold": threshold,
        "resolution_height_width": [SEG_HEIGHT, SEG_WIDTH],
        "validation_images": len(rows),
        "defective_images": len(positives),
        "defect_free_images": len(negatives),
        "global_dice": global_dice,
        "global_iou": global_iou,
        "pixel_precision": tp / (tp + fp) if tp + fp else 0.0,
        "pixel_recall": tp / (tp + fn) if tp + fn else 0.0,
        "positive_image_mean_dice": float(
            np.mean([row["dice_on_defective_image"] for row in positives])
        ),
        "defective_images_with_zero_pixel_overlap": sum(
            row["tp_pixels"] == 0 for row in positives
        ),
        "defect_free_images_with_any_predicted_pixel": sum(
            row["predicted_defect_pixels"] > 0 for row in negatives
        ),
        "negative_image_fp_pixel_rate": (
            sum(row["fp_pixels"] for row in negatives)
            / (len(negatives) * SEG_HEIGHT * SEG_WIDTH)
        ),
        "checkpoint_dice_reproduced_within_1e-4": reproduced,
        "test_evaluated": False,
        "note": (
            "Any-pixel false alarms include isolated predicted pixels. "
            "No connected-component filtering or minimum area applied."
        ),
    }

    now = datetime.now(timezone.utc)
    output_dir = (
        checkpoint_path.parent
        / f"validation_analysis_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    (output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    with (output_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    ranked_positives = sorted(
        positives,
        key=lambda row: (row["dice_on_defective_image"], row["image_id"]),
    )
    ranked_negatives = sorted(
        negatives,
        key=lambda row: (-row["fp_pixels"], row["image_id"]),
    )

    examples = [("Low Dice", row) for row in ranked_positives[:3]]
    examples.append(("Best Dice", ranked_positives[-1]))
    examples.extend(("Defect-free / highest FP", row) for row in ranked_negatives[:2])

    fig, axes = plt.subplots(
        len(examples),
        4,
        figsize=(12, 3.5 * len(examples)),
        squeeze=False,
    )

    for plot_row, (category, record) in enumerate(examples):
        image, target = loader.dataset[record["dataset_index"]]

        with torch.inference_mode():
            prediction = (
                (torch.sigmoid(model(image.unsqueeze(0).to(device)))[0, 0] >= threshold)
                .cpu()
                .numpy()
            )

        rgb = image.permute(1, 2, 0).numpy()
        actual = target[0].numpy().astype(bool)

        # TP=green, FP=red, FN=blue.
        error_colors = np.zeros_like(rgb)
        error_colors[prediction & actual] = [0, 1, 0]
        error_colors[prediction & ~actual] = [1, 0, 0]
        error_colors[~prediction & actual] = [0, 0.4, 1]

        marked = prediction | actual
        overlay = rgb.copy()
        overlay[marked] = 0.45 * rgb[marked] + 0.55 * error_colors[marked]

        axes[plot_row, 0].imshow(rgb)
        axes[plot_row, 1].imshow(actual, cmap="gray", vmin=0, vmax=1)
        axes[plot_row, 2].imshow(prediction, cmap="gray", vmin=0, vmax=1)
        axes[plot_row, 3].imshow(overlay)

        axes[plot_row, 0].set_title(f"{record['image_id']}\n{category}")
        axes[plot_row, 1].set_title("True mask")
        axes[plot_row, 2].set_title("Predicted mask")
        axes[plot_row, 3].set_title("Green TP / Red FP / Blue FN")

        for axis in axes[plot_row]:
            axis.axis("off")

    fig.tight_layout()
    preview_path = output_dir / "validation_examples.png"
    fig.savefig(preview_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Validation global Dice: {global_dice:.4f}")
    print(f"Validation global IoU: {global_iou:.4f}")
    print(f"Saved checkpoint Dice reproduced: {reproduced}")
    print(
        "Defective images with zero pixel overlap: "
        f"{summary['defective_images_with_zero_pixel_overlap']}"
        f"/{len(positives)}"
    )
    print(
        "Defect-free images with any predicted pixel: "
        f"{summary['defect_free_images_with_any_predicted_pixel']}"
        f"/{len(negatives)}"
    )

    if not reproduced:
        print(
            "WARNING: metrics differ from the checkpoint. "
            "Check preprocessing and model code before drawing conclusions."
        )

    print(f"Results saved: {output_dir}")
    print(f"Preview: {preview_path}")


def sweep_kolektor_thresholds(checkpoint_path):
    import csv
    import hashlib
    import json
    from datetime import datetime, timezone
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    from datasets.kolektor_sdd2 import (
        build_segmentation_loader,
        KSDD2_MANIFEST,
        SEG_HEIGHT,
        SEG_WIDTH,
    )
    from models.unet import SmallUNet

    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    settings = checkpoint["settings"]

    manifest_hash = hashlib.sha256(KSDD2_MANIFEST.read_bytes()).hexdigest()

    if settings["manifest_sha256"] != manifest_hash:
        raise ValueError("Split manifest differs from training.")

    if settings["model"] != "SmallUNet":
        raise ValueError("Expected a SmallUNet checkpoint.")

    if (settings["height"], settings["width"]) != (SEG_HEIGHT, SEG_WIDTH):
        raise ValueError("Loader resolution differs from training.")

    loader = build_segmentation_loader("val", augment=False)

    if len(loader.dataset) != settings["validation_images"]:
        raise ValueError("Validation image count differs from training.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    # Fixed grid, including the original threshold of 0.5.
    thresholds = [round(value / 100, 2) for value in range(10, 96, 5)]

    totals = {
        threshold: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "positive_dice_sum": 0.0,
            "positive_images": 0,
            "zero_overlap_images": 0,
            "negative_images": 0,
            "negative_images_with_fp": 0,
            "negative_fp_pixels": 0,
            "negative_pixels": 0,
        }
        for threshold in thresholds
    }

    with torch.inference_mode():
        for batch_index, (images, masks) in enumerate(loader, start=1):
            logits = model(images.to(device))

            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite model output.")

            scores = torch.sigmoid(logits)
            truth = masks.to(device).bool()

            axes = (1, 2, 3)
            true_area = truth.sum(dim=axes)
            positive = true_area > 0
            negative = ~positive

            positive_count = int(positive.sum().item())
            negative_count = int(negative.sum().item())

            # Reuse this batch's model output for every threshold.
            for threshold in thresholds:
                predicted = scores >= threshold

                tp = (predicted & truth).sum(dim=axes)
                fp = (predicted & ~truth).sum(dim=axes)
                fn = (~predicted & truth).sum(dim=axes)

                dice = 2 * tp.double() / (2 * tp + fp + fn).clamp_min(1)

                result = totals[threshold]
                result["tp"] += int(tp.sum().item())
                result["fp"] += int(fp.sum().item())
                result["fn"] += int(fn.sum().item())
                result["positive_dice_sum"] += dice[positive].sum().item()
                result["positive_images"] += positive_count
                result["zero_overlap_images"] += int(
                    ((tp == 0) & positive).sum().item()
                )
                result["negative_images"] += negative_count
                result["negative_images_with_fp"] += int(
                    ((fp > 0) & negative).sum().item()
                )
                result["negative_fp_pixels"] += int(fp[negative].sum().item())
                result["negative_pixels"] += negative_count * SEG_HEIGHT * SEG_WIDTH

            if batch_index % 25 == 0:
                print(
                    f"Checked {batch_index}/{len(loader)} batches",
                    flush=True,
                )

    rows = []

    for threshold in thresholds:
        result = totals[threshold]
        tp, fp, fn = result["tp"], result["fp"], result["fn"]

        rows.append(
            {
                "threshold": threshold,
                "global_dice": 2 * tp / (2 * tp + fp + fn),
                "global_iou": tp / (tp + fp + fn),
                "pixel_precision": tp / (tp + fp) if tp + fp else 0.0,
                "pixel_recall": tp / (tp + fn),
                "positive_image_mean_dice": (
                    result["positive_dice_sum"] / result["positive_images"]
                ),
                "zero_overlap_defective_images": (result["zero_overlap_images"]),
                "defect_free_images_with_any_fp": (result["negative_images_with_fp"]),
                "negative_fp_pixel_rate": (
                    result["negative_fp_pixels"] / result["negative_pixels"]
                ),
            }
        )

    baseline = next(row for row in rows if row["threshold"] == 0.5)
    saved_dice = checkpoint["validation_metrics"]["global_dice"]

    if abs(baseline["global_dice"] - saved_dice) > 1e-4:
        raise RuntimeError(
            "Threshold 0.5 did not reproduce checkpoint Dice. "
            "Resolve preprocessing differences before selecting a threshold."
        )

    selected = max(
        rows,
        key=lambda row: (row["global_dice"], row["threshold"]),
    )

    now = datetime.now(timezone.utc)
    output_dir = (
        checkpoint_path.parent / f"threshold_sweep_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    with (output_dir / "threshold_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": checkpoint["epoch"],
        "manifest_sha256": manifest_hash,
        "threshold_grid": thresholds,
        "selection_rule": (
            "Maximum validation global Dice; ties favour higher threshold"
        ),
        "baseline_threshold_0.5": baseline,
        "selected": selected,
        "test_evaluated": False,
        "checkpoint_modified": False,
        "note": (
            "Threshold selected on the same validation split used for "
            "checkpoint selection. Performance is validation-tuned, "
            "not an unbiased test estimate. No area filtering applied."
        ),
    }

    (output_dir / "selection.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for metric, label in (
        ("global_dice", "Global Dice"),
        ("pixel_precision", "Pixel precision"),
        ("pixel_recall", "Pixel recall"),
    ):
        axes[0].plot(
            thresholds,
            [row[metric] for row in rows],
            marker=".",
            label=label,
        )

    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1)
    axes[0].legend()

    axes[1].plot(
        thresholds,
        [row["defect_free_images_with_any_fp"] for row in rows],
        marker=".",
        label="Defect-free images with any FP",
    )
    axes[1].plot(
        thresholds,
        [row["zero_overlap_defective_images"] for row in rows],
        marker=".",
        label="Defective images with zero overlap",
    )
    axes[1].set_ylabel("Number of images")
    axes[1].legend(fontsize=8)

    for axis in axes:
        axis.axvline(
            selected["threshold"],
            color="black",
            linestyle="--",
            alpha=0.5,
        )
        axis.set_xlabel("Pixel threshold")
        axis.grid(alpha=0.25)

    fig.suptitle("Validation threshold sweep — fixed epoch-16 model")
    fig.tight_layout()
    fig.savefig(
        output_dir / "threshold_curves.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    print("\nThreshold 0.5 checkpoint Dice reproduced.")
    print("\nSelected validation threshold:")
    print(json.dumps(selected, indent=2))
    print(f"\nResults saved: {output_dir}")
    print("Checkpoint unchanged. Test split was not loaded.")


def evaluate_severstal_validation(checkpoint_path):
    import csv
    import hashlib
    import json
    from datetime import datetime
    from pathlib import Path

    import numpy as np
    import torch

    from datasets.severstal import (
        SEVERSTAL_MANIFEST,
        build_severstal_classification_loader,
    )
    from models.classifier import SeverstalClassifier

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    settings = checkpoint["settings"]

    if (
        settings["dataset"] != "Severstal"
        or settings["model"] != "resnet18"
        or settings["class_order"] != [1, 2, 3, 4]
    ):
        raise ValueError("Unexpected checkpoint or class order.")

    manifest_hash = hashlib.sha256(SEVERSTAL_MANIFEST.read_bytes()).hexdigest()

    if manifest_hash != settings["manifest_sha256"]:
        raise ValueError("Split manifest differs from training.")

    if (
        settings["image_height"] != 128
        or settings["image_width"] != 800
        or settings["normalization_mean"] != [0.485, 0.456, 0.406]
        or settings["normalization_std"] != [0.229, 0.224, 0.225]
    ):
        raise ValueError("Checkpoint preprocessing differs from this loader.")

    loader = build_severstal_classification_loader(
        split="val",
        batch_size=settings["batch_size"],
        augment=False,
    )

    if len(loader.dataset) == 0:
        raise ValueError("The validation dataset is empty.")

    model = SeverstalClassifier(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    threshold = float(settings["threshold"])
    all_targets = []
    all_scores = []
    image_ids = []
    loss_sum = 0.0
    sample_count = 0

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")

    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            images = batch["image"].to(device)
            targets = batch["target"].to(device)

            logits = model(images)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)

            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError("Non-finite validation outputs.")

            loss_sum += loss.item() * len(images)
            sample_count += len(images)

            all_targets.append(targets.cpu().numpy().astype(bool))
            all_scores.append(torch.sigmoid(logits).cpu().numpy())
            image_ids.extend(batch["image_id"])

            if batch_index % 50 == 0:
                print(
                    f"Checked {batch_index}/{len(loader)} batches",
                    flush=True,
                )

    truth = np.concatenate(all_targets)
    scores = np.concatenate(all_scores)
    predicted = scores >= threshold

    tp = (predicted & truth).sum(axis=0)
    fp = (predicted & ~truth).sum(axis=0)
    fn = (~predicted & truth).sum(axis=0)

    def divide(numerator, denominator):
        return np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator, dtype=np.float64),
            where=denominator != 0,
        )

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    f1 = divide(2 * tp, 2 * tp + fp + fn)
    exact = (predicted == truth).all(axis=1)

    micro_denominator = 2 * tp.sum() + fp.sum() + fn.sum()

    metrics = {
        "loss": loss_sum / sample_count,
        "macro_f1": float(f1.mean()),
        "micro_f1": (
            float(2 * tp.sum() / micro_denominator) if micro_denominator else 0.0
        ),
        "exact_match_accuracy": float(exact.mean()),
        "samples": sample_count,
        "images_with_label_errors": int((~exact).sum()),
        "per_class": {
            str(class_id): {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "tp": int(tp[index]),
                "fp": int(fp[index]),
                "fn": int(fn[index]),
                "support": int(truth[:, index].sum()),
            }
            for index, class_id in enumerate((1, 2, 3, 4))
        },
    }

    saved = checkpoint["validation_metrics"]
    reproduction = {
        "sample_count_matches": (sample_count == saved["samples"]),
        "loss_close": bool(
            np.isclose(
                metrics["loss"],
                saved["loss"],
                atol=1e-5,
                rtol=1e-4,
            )
        ),
        "macro_f1_close": bool(
            np.isclose(
                metrics["macro_f1"],
                saved["macro_f1"],
                atol=1e-6,
                rtol=0,
            )
        ),
        "per_class_counts_match": all(
            metrics["per_class"][str(class_id)][key]
            == saved["per_class"][str(class_id)][key]
            for class_id in (1, 2, 3, 4)
            for key in ("tp", "fp", "fn")
        ),
    }

    rows = []
    for index, image_id in enumerate(image_ids):
        row = {
            "image_id": image_id,
            "true_labels": ",".join(str(c + 1) for c in range(4) if truth[index, c]),
            "predicted_labels": ",".join(
                str(c + 1) for c in range(4) if predicted[index, c]
            ),
            "exact_match": bool(exact[index]),
        }

        for class_index in range(4):
            row[f"class_{class_index + 1}_score"] = float(scores[index, class_index])

        rows.append(row)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = checkpoint_path.parent / f"validation_analysis_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": checkpoint["epoch"],
        "threshold": threshold,
        "manifest_sha256": manifest_hash,
        "metrics": metrics,
        "checkpoint_reproduction": reproduction,
        "test_evaluated": False,
    }

    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    for filename, selected_rows in (
        ("predictions.csv", rows),
        (
            "errors.csv",
            [row for row in rows if not row["exact_match"]],
        ),
    ):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(selected_rows)

    print(f"\nCheckpoint epoch: {checkpoint['epoch']}")
    print(f"Validation loss: {metrics['loss']:.4f}")
    print(f"Validation macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Validation micro-F1: {metrics['micro_f1']:.4f}")
    print("Validation exact-match accuracy: " f"{metrics['exact_match_accuracy']:.2%}")

    for class_id, result in metrics["per_class"].items():
        print(
            f"Class {class_id}"
            f" | Precision={result['precision']:.4f}"
            f" Recall={result['recall']:.4f}"
            f" F1={result['f1']:.4f}"
            f" FP={result['fp']} FN={result['fn']}"
        )

    reproduced = all(reproduction.values())
    print(f"Checkpoint metrics reproduced: {reproduced}")
    print(f"Results saved: {output_dir}")
    print("Test split was not loaded or evaluated.")

    if not reproduced:
        raise RuntimeError(
            "Checkpoint reproduction mismatch. Inspect metrics.json "
            "before proceeding."
        )


def preview_severstal_validation_errors(analysis_dir):
    import csv
    import hashlib
    import json
    from pathlib import Path

    import cv2
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from datasets.severstal import (
        IMAGE_DIR,
        SEVERSTAL_MANIFEST,
        pixel_hash,
    )

    analysis_dir = Path(analysis_dir)
    report = json.loads((analysis_dir / "metrics.json").read_text(encoding="utf-8"))

    if not all(report["checkpoint_reproduction"].values()):
        raise ValueError("Checkpoint verification did not pass.")

    manifest_hash = hashlib.sha256(SEVERSTAL_MANIFEST.read_bytes()).hexdigest()
    if manifest_hash != report["manifest_sha256"]:
        raise ValueError("Split manifest changed.")

    manifest = json.loads(SEVERSTAL_MANIFEST.read_text(encoding="utf-8"))
    validation_records = {
        record["image_id"]: record for record in manifest["splits"]["val"]
    }

    def parse_labels(text):
        return {int(value) for value in text.split(",") if value.strip()}

    rows = []
    with (analysis_dir / "predictions.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        for row in csv.DictReader(handle):
            row["truth"] = parse_labels(row["true_labels"])
            row["prediction"] = parse_labels(row["predicted_labels"])
            row["scores"] = [
                float(row[f"class_{class_id}_score"]) for class_id in (1, 2, 3, 4)
            ]
            rows.append(row)

    row_ids = [row["image_id"] for row in rows]
    if len(row_ids) != len(set(row_ids)) or set(row_ids) != set(validation_records):
        raise ValueError("Predictions do not match the validation split.")

    threshold = float(report["threshold"])

    for row in rows:
        record = validation_records[row["image_id"]]
        if row["truth"] != set(record["labels"]):
            raise ValueError("CSV targets differ from the manifest.")

        scores = np.asarray(row["scores"])
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite prediction scores.")

        expected_prediction = {
            index + 1 for index, score in enumerate(scores) if score >= threshold
        }
        if row["prediction"] != expected_prediction:
            raise ValueError("CSV labels disagree with saved scores.")

    normal_rows = [row for row in rows if not row["truth"]]
    normal_false_alarms = [row for row in normal_rows if row["prediction"]]

    defective_rows = [row for row in rows if row["truth"]]
    completely_missed = [row for row in defective_rows if not row["prediction"]]
    no_correct_label = [
        row for row in defective_rows if not (row["truth"] & row["prediction"])
    ]

    # Select distinct examples deterministically.
    selected = []
    used_ids = set()

    def select_cases(description, candidates, score_key, reverse, limit=2):
        candidates = sorted(candidates, key=lambda row: row["image_id"])
        candidates = sorted(candidates, key=score_key, reverse=reverse)

        added = 0
        for row in candidates:
            if row["image_id"] in used_ids:
                continue

            selected.append((description, row))
            used_ids.add(row["image_id"])
            added += 1

            if added == limit:
                break

    select_cases(
        "Class 2 false negative",
        [row for row in rows if 2 in row["truth"] and 2 not in row["prediction"]],
        score_key=lambda row: row["scores"][1],
        reverse=False,
    )

    select_cases(
        "Class 2 false positive",
        [row for row in rows if 2 not in row["truth"] and 2 in row["prediction"]],
        score_key=lambda row: row["scores"][1],
        reverse=True,
    )

    select_cases(
        "False alarm on image without annotated defects",
        normal_false_alarms,
        score_key=lambda row: max(row["scores"]),
        reverse=True,
    )

    select_cases(
        "Class 3 false negative",
        [row for row in rows if 3 in row["truth"] and 3 not in row["prediction"]],
        score_key=lambda row: row["scores"][2],
        reverse=False,
    )

    summary = {
        "validation_images": len(rows),
        "images_without_annotated_defects": len(normal_rows),
        "normal_images_with_any_predicted_defect": len(normal_false_alarms),
        "normal_image_false_alarm_rate": (
            len(normal_false_alarms) / len(normal_rows) if normal_rows else None
        ),
        "images_with_annotated_defects": len(defective_rows),
        "defective_images_predicted_as_no_defect": len(completely_missed),
        "defective_images_with_no_correct_label": len(no_correct_label),
        "selection_policy": (
            "Up to two distinct examples per error group, prioritising "
            "lowest scores for missed classes and highest scores for "
            "false positives. These are selected errors, not a random sample."
        ),
        "selected_examples": [
            {
                "reason": reason,
                "image_id": row["image_id"],
                "true_labels": sorted(row["truth"]),
                "predicted_labels": sorted(row["prediction"]),
                "scores": row["scores"],
            }
            for reason, row in selected
        ],
        "test_evaluated": False,
    }

    if selected:
        fig, axes = plt.subplots(
            len(selected),
            1,
            figsize=(16, 2.8 * len(selected)),
            squeeze=False,
        )

        for axis, (reason, row) in zip(axes.flat, selected):
            record = validation_records[row["image_id"]]
            image = cv2.imread(str(IMAGE_DIR / row["image_id"]))

            if image is None:
                raise ValueError(f"Cannot decode: {row['image_id']}")
            if pixel_hash(image) != record["image_sha256"]:
                raise ValueError(f"Image changed: {row['image_id']}")

            axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

            score_text = "  ".join(
                f"C{index + 1}={score:.3f}" for index, score in enumerate(row["scores"])
            )
            axis.set_title(
                f"{reason} | {row['image_id']}\n"
                f"True: {sorted(row['truth']) or 'none'} | "
                f"Predicted: {sorted(row['prediction']) or 'none'} | "
                f"{score_text}",
                fontsize=10,
            )
            axis.axis("off")

        fig.tight_layout()
        preview_path = analysis_dir / "validation_errors.png"
        fig.savefig(preview_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Preview saved: {preview_path}")

    summary_path = analysis_dir / "error_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(
        "Images without annotated defects receiving a false alarm: "
        f"{len(normal_false_alarms)}/{len(normal_rows)}"
    )
    print(
        "Defective images predicted with no labels: "
        f"{len(completely_missed)}/{len(defective_rows)}"
    )
    print(
        "Defective images receiving no correct label: "
        f"{len(no_correct_label)}/{len(defective_rows)}"
    )
    print(f"Summary saved: {summary_path}")
    print("Saved validation predictions were used; no model was rerun.")
    print("Test split was not evaluated.")


def inspect_severstal_error_masks(analysis_dir):
    import hashlib
    import json
    from datetime import datetime
    from pathlib import Path

    import cv2
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from datasets.severstal import (
        CSV_PATH,
        IMAGE_DIR,
        SEVERSTAL_MANIFEST,
        SeverstalDataset,
        pixel_hash,
    )

    analysis_dir = Path(analysis_dir)

    metrics_report = json.loads(
        (analysis_dir / "metrics.json").read_text(encoding="utf-8")
    )
    error_report = json.loads(
        (analysis_dir / "error_summary.json").read_text(encoding="utf-8")
    )

    if not all(metrics_report["checkpoint_reproduction"].values()):
        raise ValueError("Checkpoint reproduction did not pass.")

    manifest_bytes = SEVERSTAL_MANIFEST.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()

    if manifest_hash != metrics_report["manifest_sha256"]:
        raise ValueError("The split manifest changed.")

    manifest = json.loads(manifest_bytes)

    if hashlib.sha256(CSV_PATH.read_bytes()).hexdigest() != manifest["csv_sha256"]:
        raise ValueError("train.csv changed since splitting.")

    validation = {row["image_id"]: row for row in manifest["splits"]["val"]}

    examples = error_report["selected_examples"]
    if not examples:
        raise ValueError("No selected errors found.")

    dataset = SeverstalDataset()
    raw_indices = {
        path.name: index for index, path in enumerate(sorted(IMAGE_DIR.glob("*.jpg")))
    }

    colors = np.array(
        [
            [255, 70, 70],
            [60, 220, 90],
            [70, 130, 255],
            [255, 200, 40],
        ],
        dtype=np.uint8,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = analysis_dir / f"mask_diagnosis_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    summaries = []

    for example in examples:
        image_id = example["image_id"]

        if image_id not in validation:
            raise ValueError(f"Not a validation image: {image_id}")

        record = validation[image_id]
        sample = dataset[raw_indices[image_id]]

        if sample["image_id"] != image_id:
            raise ValueError("Raw dataset indexing mismatch.")
        if pixel_hash(sample["image"]) != record["image_sha256"]:
            raise ValueError(f"Image changed: {image_id}")
        if pixel_hash(sample["masks"]) != record["masks_sha256"]:
            raise ValueError(f"Masks changed: {image_id}")
        if sorted(example["true_labels"]) != sorted(record["labels"]):
            raise ValueError("Saved labels differ from the manifest.")

        rgb = cv2.cvtColor(sample["image"], cv2.COLOR_BGR2RGB)
        masks = sample["masks"].astype(np.uint8)

        # Reproduce the classifier's image resize.
        small_rgb = cv2.resize(rgb, (800, 128), interpolation=cv2.INTER_AREA)

        # Two diagnostic views of the masks:
        # nearest = discrete sampled mask;
        # area = fractional foreground coverage in each resized pixel.
        small_masks = np.stack(
            [
                cv2.resize(
                    mask,
                    (800, 128),
                    interpolation=cv2.INTER_NEAREST,
                )
                for mask in masks
            ]
        )

        coverage_masks = np.stack(
            [
                cv2.resize(
                    mask.astype(np.float32),
                    (800, 128),
                    interpolation=cv2.INTER_AREA,
                )
                for mask in masks
            ]
        )

        overlay = rgb.astype(np.float32).copy()
        color_mask = np.zeros_like(rgb)
        small_color_mask = np.zeros_like(small_rgb)

        per_class = {}

        for index in range(4):
            selected = masks[index].astype(bool)
            small_selected = small_masks[index].astype(bool)

            overlay[selected] = 0.55 * overlay[selected] + 0.45 * colors[index]
            color_mask[selected] = colors[index]
            small_color_mask[small_selected] = colors[index]

            original_pixels = int(selected.sum())
            resized_pixels = int(small_selected.sum())

            per_class[str(index + 1)] = {
                "original_mask_pixels": original_pixels,
                "nearest_resized_mask_pixels": resized_pixels,
                "original_image_fraction": float(selected.mean()),
                "nearest_resized_image_fraction": float(small_selected.mean()),
                "fractional_coverage_sum_at_model_resolution": float(
                    coverage_masks[index].sum()
                ),
                "vanished_under_nearest_resize": bool(
                    original_pixels > 0 and resized_pixels == 0
                ),
            }

        fig, axes = plt.subplots(5, 1, figsize=(16, 14))

        panels = [
            (rgb, "Original image — 256 × 1600"),
            (
                overlay.astype(np.uint8),
                "Ground-truth overlay — original resolution",
            ),
            (color_mask, "Ground-truth masks — original resolution"),
            (small_rgb, "Classifier input before normalization — 128 × 800"),
            (
                small_color_mask,
                "Ground-truth masks resized with nearest neighbour",
            ),
        ]

        for axis, (image, title) in zip(axes, panels):
            axis.imshow(image, interpolation="nearest")
            axis.set_title(title, fontsize=10)
            axis.axis("off")

        score_text = "  ".join(
            f"C{index + 1}={score:.6f}" for index, score in enumerate(example["scores"])
        )

        fig.suptitle(
            f"{image_id} | {example['reason']}\n"
            f"True: {example['true_labels'] or 'none'} | "
            f"Predicted: {example['predicted_labels'] or 'none'}\n"
            f"{score_text}",
            fontsize=11,
        )

        fig.legend(
            handles=[
                Patch(
                    facecolor=colors[index] / 255.0,
                    label=f"Class {index + 1}",
                )
                for index in range(4)
            ],
            loc="lower center",
            ncol=4,
        )

        fig.tight_layout(rect=(0, 0.04, 1, 0.92))
        figure_path = output_dir / f"{Path(image_id).stem}_masks.png"
        fig.savefig(figure_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        summaries.append(
            {
                **example,
                "per_class": per_class,
                "preview": str(figure_path),
            }
        )

        vanished = [
            class_id
            for class_id, values in per_class.items()
            if values["vanished_under_nearest_resize"]
        ]
        print(
            f"{image_id} | True classes: "
            f"{example['true_labels'] or 'none'}"
            f" | Masks vanished after nearest resize: {vanished or 'none'}"
        )

    report = {
        "manifest_sha256": manifest_hash,
        "checkpoint_epoch": metrics_report["checkpoint_epoch"],
        "examples": summaries,
        "interpretation": (
            "Selected validation errors only. Mask resizing is diagnostic; "
            "the classifier trains on image-level labels. A mask surviving "
            "resizing does not prove its visual detail remains recognizable. "
            "Disappearance under nearest-neighbour sampling does not prove "
            "that the image's area-resized signal disappeared."
        ),
        "test_evaluated": False,
    }

    (output_dir / "mask_diagnosis.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nImages inspected: {len(summaries)}")
    print(f"Results saved: {output_dir}")
    print("No model inference, retraining or test evaluation was performed.")


def evaluate_gc10_loader(model, loader, device):
    """Evaluate bounding boxes on the supplied validation loader."""
    import torch
    from torchmetrics.detection.mean_ap import MeanAveragePrecision

    if getattr(loader.dataset, "split", "val") == "test":
        raise ValueError("This development function must not evaluate test.")

    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        class_metrics=True,
        backend="pycocotools",
    )

    was_training = model.training
    model.eval()
    samples = 0

    try:
        with torch.inference_mode():
            for batch_index, (images, targets) in enumerate(loader, 1):
                predictions = model([image.to(device) for image in images])

                cpu_predictions = []
                cpu_targets = []

                for prediction, target in zip(predictions, targets):
                    for key in ("boxes", "scores"):
                        if not torch.isfinite(prediction[key]).all():
                            raise RuntimeError(f"Non-finite prediction: {key}")

                    cpu_predictions.append(
                        {
                            key: prediction[key].detach().cpu()
                            for key in ("boxes", "scores", "labels")
                        }
                    )

                    # Recompute box area from the transformed boxes.
                    boxes = target["boxes"].detach().cpu()
                    cpu_target = {
                        "boxes": boxes,
                        "labels": target["labels"].detach().cpu(),
                        "area": (
                            (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                        ),
                    }

                    if "iscrowd" in target:
                        cpu_target["iscrowd"] = target["iscrowd"].detach().cpu()

                    cpu_targets.append(cpu_target)

                metric.update(cpu_predictions, cpu_targets)
                samples += len(images)

                if batch_index % 50 == 0:
                    print(
                        f"  Validation {batch_index}/{len(loader)}",
                        flush=True,
                    )

        if samples != len(loader.dataset) or samples == 0:
            raise RuntimeError("Validation sample count mismatch.")

        raw = metric.compute()

        if not torch.isfinite(raw["map"]) or raw["map"].item() < 0:
            raise RuntimeError("Validation mAP is undefined.")

        per_class = {}
        for class_id, ap, recall in zip(
            raw["classes"].reshape(-1).tolist(),
            raw["map_per_class"].reshape(-1).tolist(),
            raw["mar_100_per_class"].reshape(-1).tolist(),
        ):
            per_class[str(int(class_id))] = {
                "ap_50_95": float(ap),
                "ar_100": float(recall),
            }

        return {
            "samples": samples,
            "map": float(raw["map"]),
            "map_50": float(raw["map_50"]),
            "map_75": float(raw["map_75"]),
            "mar_100": float(raw["mar_100"]),
            "per_class": per_class,
        }

    finally:
        metric.reset()
        model.train(was_training)


def evaluate_gc10_validation(checkpoint_path):
    """Reload the best GC10 checkpoint and reproduce validation metrics."""
    import hashlib
    import json
    from datetime import datetime
    from pathlib import Path

    import numpy as np
    import torch

    from config import PROJECT_ROOT
    from datasets.gc10_det import (
        GC10DetectionDataset,
        build_gc10_loader,
    )
    from models.detectors import build_gc10_detector, GC10_CLASSES

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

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
        raise ValueError("Unexpected checkpoint architecture or class order.")

    manifest_path = PROJECT_ROOT / "data" / "splits" / "gc10_det" / "manifest.json"
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    if manifest_hash != settings["manifest_sha256"]:
        raise ValueError("Split manifest differs from training.")

    if settings["box_policy"] != GC10DetectionDataset.BOX_POLICY:
        raise ValueError("Dataset coordinate policy differs from training.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Match the model construction used during training.
    # Cached COCO weights initialize the architecture; the project
    # checkpoint below then overwrites the model's weights.
    model = build_gc10_detector(pretrained=True)

    # Restore inference settings, which are not part of state_dict.
    model.transform.min_size = tuple(settings["min_size"])
    model.transform.max_size = settings["max_size"]
    model.transform.image_mean = settings["normalization_mean"]
    model.transform.image_std = settings["normalization_std"]

    model.roi_heads.score_thresh = settings["evaluation_score_threshold"]
    model.roi_heads.nms_thresh = settings["nms_threshold"]
    model.roi_heads.detections_per_img = settings["max_detections_per_image"]

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.to(device).eval()

    loader = build_gc10_loader(
        split="val",
        batch_size=settings["batch_size"],
        augment=False,
    )

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Validation images: {len(loader.dataset)}")

    metrics = evaluate_gc10_loader(model, loader, device)
    saved = checkpoint["validation_metrics"]

    def close(left, right):
        return bool(np.isclose(left, right, atol=1e-5, rtol=1e-4))

    reproduction = {
        "sample_count_matches": metrics["samples"] == saved["samples"],
    }

    for key in ("map", "map_50", "map_75", "mar_100"):
        reproduction[f"{key}_matches"] = close(metrics[key], saved[key])

    class_keys_match = set(metrics["per_class"]) == set(saved["per_class"])
    reproduction["class_ids_match"] = class_keys_match

    reproduction["per_class_metrics_match"] = class_keys_match and all(
        close(
            metrics["per_class"][class_id][key],
            saved["per_class"][class_id][key],
        )
        for class_id in metrics["per_class"]
        for key in ("ap_50_95", "ar_100")
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = checkpoint_path.parent / f"validation_analysis_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": checkpoint["epoch"],
        "manifest_sha256": manifest_hash,
        "metrics": metrics,
        "saved_validation_metrics": saved,
        "checkpoint_reproduction": reproduction,
        "test_evaluated": False,
    }

    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\nVALIDATION RESULTS")
    print(f"mAP@0.50:0.95: {metrics['map']:.4f}")
    print(f"mAP@0.50:      {metrics['map_50']:.4f}")
    print(f"mAP@0.75:      {metrics['map_75']:.4f}")
    print(f"AR@100:        {metrics['mar_100']:.4f}")

    print("\nPER-CLASS RESULTS")
    for class_id, values in metrics["per_class"].items():
        class_name = GC10_CLASSES[int(class_id) - 1]
        print(
            f"{int(class_id):2d} {class_name:16s}"
            f" | AP@0.50:0.95={values['ap_50_95']:.4f}"
            f" | AR@100={values['ar_100']:.4f}"
        )

    reproduced = all(reproduction.values())
    print(f"\nCheckpoint metrics reproduced: {reproduced}")
    print(f"Results saved: {output_dir}")
    print("Test split was not loaded or evaluated.")

    if not reproduced:
        raise RuntimeError(
            "Checkpoint reproduction mismatch. Inspect metrics.json "
            "before proceeding to app integration."
        )

    return output_dir


def preview_gc10_validation(analysis_dir, display_threshold=0.5):
    """Preview deterministic validation examples covering all ten classes.

    The display threshold only filters visualization.
    It does not change the checkpoint or saved mAP evaluation.
    """
    import hashlib
    import json
    from datetime import datetime
    from pathlib import Path

    import torch
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from config import PROJECT_ROOT
    from datasets.gc10_det import GC10DetectionDataset
    from models.detectors import build_gc10_detector, GC10_CLASSES

    if not 0 <= display_threshold <= 1:
        raise ValueError("Display threshold must be between 0 and 1.")

    analysis_dir = Path(analysis_dir)
    report = json.loads((analysis_dir / "metrics.json").read_text(encoding="utf-8"))

    reproduction = report["checkpoint_reproduction"]
    if not reproduction or not all(reproduction.values()):
        raise ValueError("Checkpoint reproduction must pass first.")

    checkpoint_path = Path(report["checkpoint"])
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    settings = checkpoint["settings"]

    if (
        settings["dataset"] != "GC10-DET"
        or settings["class_order"] != list(range(1, 11))
        or settings["class_names"] != list(GC10_CLASSES)
    ):
        raise ValueError("Unexpected checkpoint or class order.")

    if checkpoint["epoch"] != report["checkpoint_epoch"]:
        raise ValueError("Checkpoint epoch differs from validation report.")

    manifest_path = PROJECT_ROOT / "data" / "splits" / "gc10_det" / "manifest.json"
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    if (
        manifest_hash != settings["manifest_sha256"]
        or manifest_hash != report["manifest_sha256"]
    ):
        raise ValueError("Split manifest differs from validation.")

    if settings["box_policy"] != GC10DetectionDataset.BOX_POLICY:
        raise ValueError("Coordinate policy differs from training.")

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Preserve the architecture used during training.
    model = build_gc10_detector(pretrained=True)

    model.transform.min_size = tuple(settings["min_size"])
    model.transform.max_size = settings["max_size"]
    model.transform.image_mean = settings["normalization_mean"]
    model.transform.image_std = settings["normalization_std"]
    model.roi_heads.score_thresh = settings["evaluation_score_threshold"]
    model.roi_heads.nms_thresh = settings["nms_threshold"]
    model.roi_heads.detections_per_img = settings["max_detections_per_image"]

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()

    dataset = GC10DetectionDataset(split="val", augment=False)

    # Choose the first validation occurrence of each class.
    # Selection uses annotations, never prediction quality.
    first_index_for_class = {}
    for index in range(len(dataset)):
        _, target = dataset[index]

        for class_id in target["labels"].tolist():
            first_index_for_class.setdefault(int(class_id), index)

        if len(first_index_for_class) == 10:
            break

    missing = set(range(1, 11)) - set(first_index_for_class)
    if missing:
        raise ValueError(f"Validation classes missing: {sorted(missing)}")

    # One image may cover multiple classes; preview it only once.
    selected_indices = sorted(set(first_index_for_class.values()))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = analysis_dir / f"box_previews_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    colors = plt.get_cmap("tab10")

    def draw_boxes(axis, image, boxes, labels, scores=None):
        axis.imshow(image)
        axis.axis("off")

        for position, (box, class_id) in enumerate(zip(boxes, labels)):
            class_id = int(class_id)
            x1, y1, x2, y2 = box
            color = colors(class_id - 1)

            axis.add_patch(
                Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    fill=False,
                    edgecolor=color,
                    linewidth=1.8,
                )
            )

            label = GC10_CLASSES[class_id - 1]
            if scores is not None:
                label += f" {scores[position]:.3f}"

            axis.text(
                x1,
                max(0, y1 - 5),
                label,
                fontsize=7,
                color="black",
                bbox={
                    "facecolor": color,
                    "alpha": 0.85,
                    "edgecolor": "none",
                    "pad": 2,
                },
            )

    records = []
    batch_size = settings["batch_size"]

    # Use the same sequential batch grouping as validation.
    # This avoids changing image padding just for selected examples.
    selected_set = set(selected_indices)
    batch_starts = sorted(
        {(index // batch_size) * batch_size for index in selected_indices}
    )

    with torch.inference_mode():
        for start in batch_starts:
            indices = list(range(start, min(start + batch_size, len(dataset))))
            samples = [dataset[index] for index in indices]

            predictions = model([image.to(device) for image, _ in samples])

            for index, (image, target), prediction in zip(
                indices, samples, predictions
            ):
                if index not in selected_set:
                    continue

                if (
                    not torch.isfinite(prediction["boxes"]).all()
                    or not torch.isfinite(prediction["scores"]).all()
                ):
                    raise RuntimeError("Non-finite predictions.")

                keep = prediction["scores"] >= display_threshold

                boxes = prediction["boxes"][keep].cpu().tolist()
                labels = prediction["labels"][keep].cpu().tolist()
                scores = prediction["scores"][keep].cpu().tolist()

                true_boxes = target["boxes"].cpu().tolist()
                true_labels = target["labels"].cpu().tolist()

                image_array = image.cpu().permute(1, 2, 0).numpy()
                filename = f"validation_index_{index:04d}.png"

                fig, axes = plt.subplots(1, 2, figsize=(18, 5))
                draw_boxes(axes[0], image_array, true_boxes, true_labels)
                draw_boxes(axes[1], image_array, boxes, labels, scores)

                axes[0].set_title(f"Ground truth — {len(true_boxes)} boxes")
                axes[1].set_title(
                    f"Predictions ≥ {display_threshold:.2f}" f" — {len(boxes)} boxes"
                )

                fig.suptitle(
                    f"GC10 validation index {index}"
                    f" | Checkpoint epoch {checkpoint['epoch']}"
                )
                fig.tight_layout()
                fig.savefig(
                    output_dir / filename,
                    dpi=160,
                    bbox_inches="tight",
                )
                plt.close(fig)

                records.append(
                    {
                        "validation_index": index,
                        "preview": filename,
                        "true_boxes": true_boxes,
                        "true_labels": true_labels,
                        "predicted_boxes": boxes,
                        "predicted_labels": labels,
                        "predicted_scores": scores,
                    }
                )

    summary = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint["epoch"],
        "manifest_sha256": manifest_hash,
        "display_threshold": display_threshold,
        "selection": (
            "First validation occurrence of each class; "
            "duplicate image selections removed."
        ),
        "class_to_validation_index": {
            str(key): value for key, value in sorted(first_index_for_class.items())
        },
        "examples": sorted(records, key=lambda row: row["validation_index"]),
        "note": (
            "Illustrative class-coverage examples, not a representative "
            "error-rate estimate. Scores are not calibrated probabilities."
        ),
        "test_evaluated": False,
    }

    (output_dir / "preview_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(f"\nPreview images saved: {len(records)}")
    print("Ground-truth class coverage: 10/10")
    print(f"Results saved: {output_dir}")
    print("Checkpoint and saved validation metrics unchanged.")
    print("Test split was not loaded.")
    return output_dir


from uuid import uuid4

EXPECTED_CHECKPOINT = "80089355d4b0afb26cfb4331079590c8a0494d097284f30774139f06dcbafe0f"


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def evaluate_neu_detection_test():
    import torch
    import torchvision
    import torchmetrics
    from config import OUTPUT_DIR, SPLIT_MANIFEST, NEU_CLASSES
    from datasets.neu_det import build_neu_detection_loader
    from models.detectors import build_neu_retinanet
    from engine.train import evaluate_neu_detection_loader, _verify_sources

    checkpoint_path = (
        Path(OUTPUT_DIR)
        / "checkpoints/neu_retinanet_20261112_054656_543490/best_model.pt"
    )
    before = sha256(checkpoint_path)
    if before != EXPECTED_CHECKPOINT:
        raise RuntimeError(
            "Checkpoint differs from the audited model. Stop and review before testing."
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    if settings["class_order"] != list(NEU_CLASSES):
        raise RuntimeError("Class order differs from the saved settings.")
    if sha256(SPLIT_MANIFEST) != settings["manifest_sha256"]:
        raise RuntimeError("Split manifest differs from training.")
    if (
        settings["model"] != "retinanet_resnet50_fpn_v2"
        or settings["precision"] != "float32"
    ):
        raise RuntimeError("Unexpected model or precision.")

    torch.manual_seed(settings["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = settings["tf32"]
    torch.backends.cudnn.allow_tf32 = settings["tf32"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_neu_retinanet(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.transform.min_size = (settings["min_size"],)
    model.transform.max_size = settings["max_size"]
    model.score_thresh = settings["score_threshold_for_ap"]
    model.nms_thresh = settings["nms_threshold"]
    model.detections_per_img = settings["detections_per_image"]
    model.topk_candidates = settings["topk_candidates"]
    model.to(device).eval()
    del checkpoint

    loader = build_neu_detection_loader("test", batch_size=settings["batch_size"])
    if loader.dataset.split != "test" or len(loader.dataset) != 270:
        raise RuntimeError("Expected the audited 270-image NEU test split.")
    if loader.dataset.manifest_sha256 != settings["manifest_sha256"]:
        raise RuntimeError("Loader manifest differs from training.")
    _verify_sources(loader.dataset)

    class ProgressLoader:
        dataset = loader.dataset

        def __iter__(self):
            seen = 0
            for images, targets in loader:
                yield images, targets
                seen += len(images)
                if seen % 50 == 0 or seen == len(self.dataset):
                    print(f"  Test images: {seen}/{len(self.dataset)}", flush=True)

    print(f"Checkpoint: {checkpoint_path}\nDevice: {device}", flush=True)
    print(
        f"Fixed AP score cutoff: {model.score_thresh} | NMS: {model.nms_thresh}",
        flush=True,
    )
    metrics = evaluate_neu_detection_loader(model, ProgressLoader(), device)
    _verify_sources(loader.dataset)
    after = sha256(checkpoint_path)
    if after != before:
        raise RuntimeError("Checkpoint changed during evaluation.")
    report = {
        "dataset": "NEU-DET",
        "task": "detection",
        "split": "test",
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": before,
        "checkpoint_unchanged": True,
        "manifest_sha256": loader.dataset.manifest_sha256,
        "test_annotations_sha256": loader.dataset.annotations_sha256,
        "settings": settings,
        "metrics": metrics,
        "test_evaluated": True,
        "threshold_tuned_on_test": False,
        "training_performed": False,
        "metric_protocol": "Same shared evaluator as validation; COCO bbox AP, max detections 1/10/100; slot 0 excluded.",
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "torchmetrics_version": str(torchmetrics.__version__),
        "device": str(device),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    destination = (
        checkpoint_path.parent
        / f"test_evaluation_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    )
    destination.mkdir(parents=True, exist_ok=False)
    path = destination / "metrics.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("\nNEU RETINANET TEST RESULTS")
    print(json.dumps(metrics, indent=2))
    print(f"Results saved: {path}")
    print(
        "Checkpoint unchanged. No training or validation images loaded. No threshold tuning performed."
    )


def evaluate_neu_classification_test():
    """Evaluate the audited NEU classifier on all 270 held-out test images."""
    import csv
    import hashlib
    import json
    from datetime import datetime, timezone
    from pathlib import Path
    from uuid import uuid4

    import numpy as np
    import torch
    import torchvision
    from torch.utils.data import DataLoader
    from sklearn.metrics import (
        f1_score,
        multilabel_confusion_matrix,
        precision_recall_fscore_support,
    )
    from torchvision import transforms
    from config import CLASSIFIER_CHECKPOINT, NEU_CLASSES, SPLIT_MANIFEST
    from datasets.neu_det import NEUClassificationDataset
    from models.classifier import DefectClassifier

    def file_hash(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    checkpoint_path = Path(CLASSIFIER_CHECKPOINT)
    expected_hash = "7de5aca752fb453944733f2f17232448c3177d3516890fb817977f287c47b666"
    checkpoint_hash = file_hash(checkpoint_path)
    if checkpoint_hash != expected_hash:
        raise RuntimeError("Checkpoint differs from the audited NEU classifier.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    settings = checkpoint["settings"]

    if settings["class_order"] != list(NEU_CLASSES):
        raise ValueError("Checkpoint class order differs from config")

    current_split_hash = hashlib.sha256(SPLIT_MANIFEST.read_bytes()).hexdigest()

    if current_split_hash != settings["split_sha256"]:
        raise ValueError("The split manifest differs from the training run.")

    threshold = float(settings["prediction_threshold"])

    if threshold != 0.5:
        raise ValueError("Invalid saved prediction threshold")

    dataset = NEUClassificationDataset("test")
    loader = DataLoader(
        dataset,
        batch_size=int(settings["batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    if len(dataset) != 270:
        raise ValueError("Expected 270 test images")

    # Match saved validation preprocessing; no augmentation.
    image_size = int(settings["image_size"])

    dataset.transform = transforms.Compose(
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

    # No new pretrained download: load our trained weights instead.
    model = DefectClassifier(pretrained=False)
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.to(device)
    model.eval()

    criterion = torch.nn.BCEWithLogitsLoss()

    print(f"Checkpoint: {checkpoint_path}\nDevice: {device}", flush=True)
    print(f"Test images: {len(dataset)} | Fixed threshold: {threshold}", flush=True)
    targets_list = []
    probability_list = []
    total_loss = 0.0
    sample_count = 0

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, targets)

            if not torch.isfinite(logits).all().item():
                raise RuntimeError("Non-finite model outputs")

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite test loss")

            total_loss += loss.item() * images.shape[0]
            sample_count += images.shape[0]

            targets_list.append(targets.cpu())
            probability_list.append(torch.sigmoid(logits).cpu())

    if file_hash(checkpoint_path) != checkpoint_hash:
        raise RuntimeError("Checkpoint changed during evaluation.")
    if file_hash(SPLIT_MANIFEST) != current_split_hash:
        raise RuntimeError("Split manifest changed during evaluation.")

    y_true = torch.cat(targets_list).numpy().astype(int)
    probabilities = torch.cat(probability_list).numpy()
    y_pred = (probabilities >= threshold).astype(int)

    if sample_count != len(dataset.records):
        raise ValueError("Prediction count does not match manifest")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        average=None,
        zero_division=0,
    )

    matrices = multilabel_confusion_matrix(y_true, y_pred)

    per_class = {}

    for index, name in enumerate(NEU_CLASSES):
        tn, fp, fn, tp = matrices[index].ravel()

        per_class[name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "true_positive": int(tp),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_negative": int(tn),
        }

    def label_text(indices):
        names = [NEU_CLASSES[index] for index in indices]
        return " | ".join(names) if names else "(none)"

    prediction_rows = []
    error_rows = []

    # Test loader preserves manifest order.
    for index, record in enumerate(dataset.records):
        missed = np.flatnonzero((y_true[index] == 1) & (y_pred[index] == 0))
        extra = np.flatnonzero((y_true[index] == 0) & (y_pred[index] == 1))

        row = {
            "image_id": record["image_id"],
            "true_labels": label_text(np.flatnonzero(y_true[index])),
            "predicted_labels": label_text(np.flatnonzero(y_pred[index])),
            "missed_labels": label_text(missed),
            "extra_labels": label_text(extra),
            "wrong_label_count": int(len(missed) + len(extra)),
        }

        for class_index, name in enumerate(NEU_CLASSES):
            row[f"score_{name}"] = float(probabilities[index, class_index])

        prediction_rows.append(row)

        if row["wrong_label_count"] > 0:
            error_rows.append(row)

    metrics = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "split": "test",
        "dataset": "NEU-DET",
        "task": "multi_label_classification",
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_unchanged": True,
        "settings": settings,
        "threshold_tuned_on_test": False,
        "training_performed": False,
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "split_sha256": current_split_hash,
        "threshold": threshold,
        "images": sample_count,
        "loss": total_loss / sample_count,
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "micro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="micro",
                zero_division=0,
            )
        ),
        "exact_match_ratio": float(np.mean(np.all(y_true == y_pred, axis=1))),
        "images_with_any_label_error": len(error_rows),
        "per_class": per_class,
        "test_evaluated": True,
    }

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")

    output_dir = (
        checkpoint_path.parent / f"test_evaluation_{timestamp}_{uuid4().hex[:8]}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    for filename, rows in (
        ("predictions.csv", prediction_rows),
        ("errors.csv", error_rows),
    ):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(prediction_rows[0]),
            )
            writer.writeheader()
            writer.writerows(rows)

    print("Checkpoint epoch:", checkpoint["epoch"])
    print(f"Test loss: {metrics['loss']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Micro-F1: {metrics['micro_f1']:.4f}")
    print(f"Exact-match ratio: {metrics['exact_match_ratio']:.4f}")
    print("Images with any label error:", len(error_rows))

    print("\nPer-class results:")
    for name, values in per_class.items():
        print(
            f"{name:17s}"
            f" Precision={values['precision']:.4f}"
            f" Recall={values['recall']:.4f}"
            f" F1={values['f1']:.4f}"
            f" FP={values['false_positive']}"
            f" FN={values['false_negative']}"
        )

    print("\nCheckpoint unchanged. No training or validation images loaded.")
    print("No threshold tuning performed.")
    print("Results saved:", output_dir)
    return output_dir


def _final_test_guard(checkpoint_path, expected_hash):
    """Freeze the audited checkpoint before opening any test loader."""
    import torch

    checkpoint_path = Path(checkpoint_path)
    if sha256(checkpoint_path) != expected_hash:
        raise RuntimeError(f"Checkpoint differs from inventory: {checkpoint_path}")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return expected_hash


def _save_final_test(
    checkpoint_path,
    expected_hash,
    manifest_path,
    settings,
    epoch,
    metrics,
    expected_images,
    dataset_name,
    task,
):
    from uuid import uuid4
    import torch
    import torchvision

    checkpoint_path = Path(checkpoint_path)
    if sha256(checkpoint_path) != expected_hash:
        raise RuntimeError("Checkpoint changed during test evaluation.")
    if sha256(manifest_path) != settings["manifest_sha256"]:
        raise RuntimeError("Manifest changed during test evaluation.")
    seen = metrics.get("samples", metrics.get("images"))
    if not expected_images or seen != expected_images:
        raise RuntimeError(f"Incomplete test evaluation: {seen}/{expected_images}")
    destination = checkpoint_path.parent / (
        f"test_evaluation_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}"
    )
    report = {
        "dataset": dataset_name,
        "task": task,
        "split": "test",
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": int(epoch),
        "checkpoint_sha256": expected_hash,
        "checkpoint_unchanged": True,
        "manifest_sha256": settings["manifest_sha256"],
        "settings": settings,
        "metrics": metrics,
        "test_evaluated": True,
        "threshold_tuned_on_test": False,
        "training_performed": False,
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
    }
    serialized = json.dumps(report, indent=2, allow_nan=False)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "metrics.json").write_text(serialized, encoding="utf-8")
    print(f"\n{dataset_name} {task.upper()} TEST RESULTS")
    print(json.dumps(metrics, indent=2, allow_nan=False))
    print(f"Results saved: {destination}")
    print(
        "Checkpoint unchanged. No training or validation images loaded. No threshold tuning."
    )
    return destination


def evaluate_severstal_classification_test():
    from config import SEVERSTAL_CHECKPOINT

    checkpoint_path = SEVERSTAL_CHECKPOINT
    expected_hash = _final_test_guard(
        checkpoint_path,
        "bbab92dc3d1c5ca725086d6e21d9aae3f3b0512816ace3d4bd087c6007957f73",
    )
    import csv
    import hashlib
    import json
    from datetime import datetime
    from pathlib import Path

    import numpy as np
    import torch

    from datasets.severstal import (
        SEVERSTAL_MANIFEST,
        build_severstal_classification_loader,
    )
    from models.classifier import SeverstalClassifier

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    settings = checkpoint["settings"]

    if (
        settings["dataset"] != "Severstal"
        or settings["model"] != "resnet18"
        or settings["class_order"] != [1, 2, 3, 4]
    ):
        raise ValueError("Unexpected checkpoint or class order.")

    manifest_hash = hashlib.sha256(SEVERSTAL_MANIFEST.read_bytes()).hexdigest()

    if manifest_hash != settings["manifest_sha256"]:
        raise ValueError("Split manifest differs from training.")

    if (
        settings["image_height"] != 128
        or settings["image_width"] != 800
        or settings["normalization_mean"] != [0.485, 0.456, 0.406]
        or settings["normalization_std"] != [0.229, 0.224, 0.225]
    ):
        raise ValueError("Checkpoint preprocessing differs from this loader.")

    loader = build_severstal_classification_loader(
        split="test",
        batch_size=settings["batch_size"],
        augment=False,
    )

    if len(loader.dataset) == 0:
        raise ValueError("The test dataset is empty.")

    model = SeverstalClassifier(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    threshold = float(settings["threshold"])
    if threshold != 0.5:
        raise ValueError("Expected the saved threshold of 0.5.")
    all_targets = []
    all_scores = []
    image_ids = []
    loss_sum = 0.0
    sample_count = 0

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")

    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            images = batch["image"].to(device)
            targets = batch["target"].to(device)

            logits = model(images)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)

            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError("Non-finite test outputs.")

            loss_sum += loss.item() * len(images)
            sample_count += len(images)

            all_targets.append(targets.cpu().numpy().astype(bool))
            all_scores.append(torch.sigmoid(logits).cpu().numpy())
            image_ids.extend(batch["image_id"])

            if batch_index % 50 == 0:
                print(
                    f"Checked {batch_index}/{len(loader)} batches",
                    flush=True,
                )

    truth = np.concatenate(all_targets)
    scores = np.concatenate(all_scores)
    predicted = scores >= threshold

    tp = (predicted & truth).sum(axis=0)
    fp = (predicted & ~truth).sum(axis=0)
    fn = (~predicted & truth).sum(axis=0)

    def divide(numerator, denominator):
        return np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator, dtype=np.float64),
            where=denominator != 0,
        )

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    f1 = divide(2 * tp, 2 * tp + fp + fn)
    exact = (predicted == truth).all(axis=1)

    micro_denominator = 2 * tp.sum() + fp.sum() + fn.sum()

    metrics = {
        "loss": loss_sum / sample_count,
        "macro_f1": float(f1.mean()),
        "micro_f1": (
            float(2 * tp.sum() / micro_denominator) if micro_denominator else 0.0
        ),
        "exact_match_accuracy": float(exact.mean()),
        "samples": sample_count,
        "images_with_label_errors": int((~exact).sum()),
        "per_class": {
            str(class_id): {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "tp": int(tp[index]),
                "fp": int(fp[index]),
                "fn": int(fn[index]),
                "support": int(truth[:, index].sum()),
            }
            for index, class_id in enumerate((1, 2, 3, 4))
        },
    }

    rows = []
    for index, image_id in enumerate(image_ids):
        row = {
            "image_id": image_id,
            "true_labels": ",".join(str(c + 1) for c in range(4) if truth[index, c]),
            "predicted_labels": ",".join(
                str(c + 1) for c in range(4) if predicted[index, c]
            ),
            "exact_match": bool(exact[index]),
        }

        for class_index in range(4):
            row[f"class_{class_index + 1}_score"] = float(scores[index, class_index])

        rows.append(row)

    output_dir = _save_final_test(
        checkpoint_path,
        expected_hash,
        SEVERSTAL_MANIFEST,
        settings,
        checkpoint["epoch"],
        metrics,
        len(loader.dataset),
        "Severstal",
        "classification",
    )
    for filename, selected in (
        ("predictions.csv", rows),
        ("errors.csv", [r for r in rows if not r["exact_match"]]),
    ):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(selected)
    return output_dir


def evaluate_gc10_detection_test():
    from config import GC10_CHECKPOINT

    checkpoint_path = GC10_CHECKPOINT
    expected_hash = _final_test_guard(
        checkpoint_path,
        "d96a16fe008d4b8684c569675a0ec04363605a9f028e8f62d1ed935b74d783de",
    )
    """Evaluate the frozen GC10 detector on test images."""
    import hashlib
    import json
    from datetime import datetime
    from pathlib import Path

    import numpy as np
    import torch

    from config import PROJECT_ROOT
    from datasets.gc10_det import (
        GC10DetectionDataset,
        build_gc10_loader,
    )
    from models.detectors import build_gc10_detector, GC10_CLASSES

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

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
        raise ValueError("Unexpected checkpoint architecture or class order.")

    manifest_path = PROJECT_ROOT / "data" / "splits" / "gc10_det" / "manifest.json"
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    if manifest_hash != settings["manifest_sha256"]:
        raise ValueError("Split manifest differs from training.")

    if settings["box_policy"] != GC10DetectionDataset.BOX_POLICY:
        raise ValueError("Dataset coordinate policy differs from training.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Match the model construction used during training.
    # Cached COCO weights initialize the architecture; the project
    # checkpoint below then overwrites the model's weights.
    model = build_gc10_detector(pretrained=True)

    # Restore inference settings, which are not part of state_dict.
    model.transform.min_size = tuple(settings["min_size"])
    model.transform.max_size = settings["max_size"]
    model.transform.image_mean = settings["normalization_mean"]
    model.transform.image_std = settings["normalization_std"]

    model.roi_heads.score_thresh = settings["evaluation_score_threshold"]
    model.roi_heads.nms_thresh = settings["nms_threshold"]
    model.roi_heads.detections_per_img = settings["max_detections_per_image"]

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.to(device).eval()

    loader = build_gc10_loader(
        split="test",
        batch_size=settings["batch_size"],
        augment=False,
    )

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Test images: {len(loader.dataset)}")

    metrics = evaluate_gc10_loader(model, loader, device)
    return _save_final_test(
        checkpoint_path,
        expected_hash,
        manifest_path,
        settings,
        checkpoint["epoch"],
        metrics,
        len(loader.dataset),
        "GC10-DET",
        "detection",
    )


def evaluate_kolektor_segmentation_test():
    from config import SEGMENTATION_CHECKPOINT

    checkpoint_path = SEGMENTATION_CHECKPOINT
    expected_hash = _final_test_guard(
        checkpoint_path,
        "fc852bab11d3c7b0d7ffdae9942c45b112ee309468a4c95bea623749df3712b2",
    )
    import csv
    import hashlib
    import json
    from datetime import datetime, timezone
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    from datasets.kolektor_sdd2 import (
        build_segmentation_loader,
        KSDD2_MANIFEST,
        SEG_HEIGHT,
        SEG_WIDTH,
    )
    from models.unet import SmallUNet

    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    settings = checkpoint["settings"]

    current_hash = hashlib.sha256(KSDD2_MANIFEST.read_bytes()).hexdigest()

    if settings["manifest_sha256"] != current_hash:
        raise ValueError("Split manifest differs from the training run.")

    if settings["model"] != "SmallUNet":
        raise ValueError("This checkpoint is not a SmallUNet.")

    if (settings["height"], settings["width"]) != (SEG_HEIGHT, SEG_WIDTH):
        raise ValueError("Loader resolution differs from the checkpoint.")

    threshold = float(settings["threshold"])
    loader = build_segmentation_loader("test", augment=False, balanced=False)

    if not len(loader.dataset):
        raise ValueError("Empty test split.")
    if threshold != 0.5:
        raise ValueError("Expected the saved threshold of 0.5.")
    print(f"KolektorSDD2 test images: {len(loader.dataset)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    rows = []
    offset = 0

    with torch.inference_mode():
        for images, masks in loader:
            logits = model(images.to(device))

            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite model output.")

            predictions = (torch.sigmoid(logits) >= threshold).cpu()
            truth = masks.bool()

            for index in range(images.size(0)):
                record = loader.dataset.records[offset]
                predicted = predictions[index, 0]
                actual = truth[index, 0]

                tp = int((predicted & actual).sum().item())
                fp = int((predicted & ~actual).sum().item())
                fn = int((~predicted & actual).sum().item())

                actual_area = int(actual.sum().item())
                predicted_area = int(predicted.sum().item())
                has_defect = actual_area > 0

                # Defect-free images are assessed separately using FP area.
                dice = 2 * tp / (2 * tp + fp + fn) if has_defect else None
                iou = tp / (tp + fp + fn) if has_defect else None

                rows.append(
                    {
                        "dataset_index": offset,
                        "image_id": record["image_id"],
                        "has_defect": has_defect,
                        "true_defect_pixels": actual_area,
                        "predicted_defect_pixels": predicted_area,
                        "tp_pixels": tp,
                        "fp_pixels": fp,
                        "fn_pixels": fn,
                        "dice_on_defective_image": dice,
                        "iou_on_defective_image": iou,
                        "fp_fraction_of_image": fp / actual.numel(),
                    }
                )
                offset += 1

    if offset != len(loader.dataset):
        raise RuntimeError("Incomplete test evaluation.")

    positives = [row for row in rows if row["has_defect"]]
    negatives = [row for row in rows if not row["has_defect"]]

    tp = sum(row["tp_pixels"] for row in rows)
    fp = sum(row["fp_pixels"] for row in rows)
    fn = sum(row["fn_pixels"] for row in rows)

    global_dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    global_iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0

    metrics = {
        "images": len(rows),
        "threshold": threshold,
        "resolution_height_width": [SEG_HEIGHT, SEG_WIDTH],
        "defective_images": len(positives),
        "defect_free_images": len(negatives),
        "global_dice": global_dice,
        "global_iou": global_iou,
        "tp_pixels": tp,
        "fp_pixels": fp,
        "fn_pixels": fn,
        "pixel_precision": tp / (tp + fp) if tp + fp else 0.0,
        "pixel_recall": tp / (tp + fn) if tp + fn else 0.0,
        "positive_image_mean_dice": (
            float(np.mean([r["dice_on_defective_image"] for r in positives]))
            if positives
            else None
        ),
        "defective_images_with_zero_pixel_overlap": sum(
            r["tp_pixels"] == 0 for r in positives
        ),
        "defect_free_images_with_any_predicted_pixel": sum(
            r["predicted_defect_pixels"] > 0 for r in negatives
        ),
        "negative_image_fp_pixel_rate": (
            (
                sum(r["fp_pixels"] for r in negatives)
                / (len(negatives) * SEG_HEIGHT * SEG_WIDTH)
            )
            if negatives
            else None
        ),
        "note": "No component filtering or minimum-area threshold; metrics at saved resized resolution.",
    }
    output_dir = _save_final_test(
        checkpoint_path,
        expected_hash,
        KSDD2_MANIFEST,
        settings,
        checkpoint["epoch"],
        metrics,
        len(loader.dataset),
        "KolektorSDD2",
        "segmentation",
    )
    with (output_dir / "per_image.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output_dir


def _evaluate_severstal_test_pixels(model, loader, device, threshold=0.5):
    """Pool pixel counts across the entire supplied split, then average classes.

    Images with empty masks still contribute false-positive pixels.
    This is dataset-pooled macro Dice, not competition image-averaged Dice.
    """
    import torch
    from engine.train import severstal_segmentation_loss

    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between zero and one.")
    model.eval()
    counts = torch.zeros((3, 4), dtype=torch.int64, device=device)
    loss_sum = 0.0
    image_count = 0
    with torch.inference_mode():
        for step, batch in enumerate(loader, 1):
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            logits = model(images)
            loss = severstal_segmentation_loss(logits, masks)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError("Non-finite test output/loss.")
            predicted = logits.sigmoid() >= threshold
            truth = masks.bool()
            axes = (0, 2, 3)
            counts[0] += (predicted & truth).sum(dim=axes)
            counts[1] += (predicted & ~truth).sum(dim=axes)
            counts[2] += (~predicted & truth).sum(dim=axes)
            image_count += images.shape[0]
            loss_sum += loss.item() * images.shape[0]
            if step % 100 == 0:
                print(f"  Test {step}/{len(loader)}", flush=True)
    if not image_count:
        raise ValueError("Empty test loader.")
    tp, fp, fn = counts.cpu().tolist()
    dice, iou = [], []
    for c in range(4):
        if tp[c] + fn[c] == 0:
            raise ValueError(f"Test has no positive pixels for class {c + 1}.")
        dice.append(2 * tp[c] / (2 * tp[c] + fp[c] + fn[c]))
        iou.append(tp[c] / (tp[c] + fp[c] + fn[c]))
    return {
        "loss": loss_sum / image_count,
        "macro_dice": sum(dice) / 4,
        "macro_iou": sum(iou) / 4,
        "per_class_dice": dice,
        "per_class_iou": iou,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "images": image_count,
        "threshold": threshold,
    }


def evaluate_severstal_segmentation_test():
    import torch
    from config import OUTPUT_DIR
    from datasets.severstal import (
        build_severstal_loader,
        SEVERSTAL_MANIFEST,
        CSV_PATH,
        HEIGHT,
        WIDTH,
    )
    from models.unet import SmallUNet

    checkpoint_path = (
        Path(OUTPUT_DIR)
        / "checkpoints/severstal_unet_20261105_115456_711689/best_model.pt"
    )
    expected_hash = _final_test_guard(
        checkpoint_path,
        "921e8524813bc7ca3f29d19ce34015a4c18f956f15b85ae109e5f14297b1931f",
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    if (
        settings["model"] != "SmallUNet"
        or settings["out_channels"] != 4
        or settings["class_order"] != [1, 2, 3, 4]
        or (settings["height"], settings["width"]) != (HEIGHT, WIDTH)
        or settings["threshold"] != 0.5
    ):
        raise ValueError(
            "Unexpected segmentation architecture, preprocessing or threshold."
        )
    if sha256(SEVERSTAL_MANIFEST) != settings["manifest_sha256"]:
        raise ValueError("Split manifest differs from training.")
    if sha256(CSV_PATH) != settings["csv_sha256"]:
        raise ValueError("Annotation CSV differs from training.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallUNet(out_channels=4)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    loader = build_severstal_loader(
        "test", batch_size=settings["batch_size"], augment=False
    )
    print(
        f"Severstal segmentation | Device: {device} | Test images: {len(loader.dataset)}",
        flush=True,
    )
    metrics = _evaluate_severstal_test_pixels(
        model, loader, device, threshold=settings["threshold"]
    )
    if sha256(CSV_PATH) != settings["csv_sha256"]:
        raise RuntimeError("Annotation CSV changed during evaluation.")
    return _save_final_test(
        checkpoint_path,
        expected_hash,
        SEVERSTAL_MANIFEST,
        settings,
        checkpoint["epoch"],
        metrics,
        len(loader.dataset),
        "Severstal",
        "segmentation",
    )


def evaluate_remaining_tests():
    """Run the four remaining frozen models sequentially; stop on any error."""
    import gc
    import torch

    tasks = (
        ("Severstal classification", evaluate_severstal_classification_test),
        ("Severstal segmentation", evaluate_severstal_segmentation_test),
        ("KolektorSDD2 segmentation", evaluate_kolektor_segmentation_test),
        ("GC10-DET detection", evaluate_gc10_detection_test),
    )
    results = {}
    for name, function in tasks:
        print(f"\n===== {name} =====", flush=True)
        try:
            results[name] = str(function())
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print("\nAll four test evaluations completed.")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze the saved classifier on validation data."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )
    args = parser.parse_args()

    evaluate_validation(args.checkpoint)
