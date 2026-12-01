"""Task-specific training orchestration, validation and checkpoint saving."""

import hashlib
import json
import random
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torchvision
from sklearn.metrics import f1_score
from torch import nn

from config import (
    OUTPUT_DIR,
    SPLIT_MANIFEST,
    NEU_CLASSES,
    IMAGE_SIZE,
    BATCH_SIZE,
    NUM_WORKERS,
    SEED,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE,
    PREDICTION_THRESHOLD,
)
from datasets.neu_det import build_loader
from models.classifier import DefectClassifier


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_images = 0
    all_targets = []
    all_predictions = []

    for batch_number, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, targets)

            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss at batch {batch_number}")

            if training:
                loss.backward()
                optimizer.step()

        batch_size = images.shape[0]
        total_loss += loss.item() * batch_size
        total_images += batch_size

        probabilities = torch.sigmoid(logits.detach())
        predictions = probabilities >= PREDICTION_THRESHOLD

        all_targets.append(targets.detach().cpu())
        all_predictions.append(predictions.cpu())

        if training and batch_number % 20 == 0:
            print(
                f"  Batch {batch_number}/{len(loader)}"
                f" | Running loss: {total_loss / total_images:.4f}",
                flush=True,
            )

    if total_images == 0:
        raise ValueError("The data loader contains no images")

    y_true = torch.cat(all_targets).numpy().astype(int)
    y_pred = torch.cat(all_predictions).numpy().astype(int)

    per_class_f1 = f1_score(
        y_true,
        y_pred,
        average=None,
        zero_division=0,
    )

    return {
        "loss": total_loss / total_images,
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
        "per_class_f1": {
            name: float(score) for name, score in zip(NEU_CLASSES, per_class_f1)
        },
    }


def save_learning_curves(history, output_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [record["epoch"] for record in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    for split in ("train", "val"):
        axes[0].plot(
            epochs,
            [record[split]["loss"] for record in history],
            label=split,
        )

        axes[1].plot(
            epochs,
            [record[split]["macro_f1"] for record in history],
            label=split,
        )

    axes[0].set_title("Binary cross-entropy loss")
    axes[0].set_ylabel("Loss")

    axes[1].set_title("Macro-F1 at threshold 0.5")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0, 1)

    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend()
        axis.grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def train():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_id = datetime.now(timezone.utc).strftime("neu_resnet18_%Y%m%d_%H%M%S_%f")

    run_dir = OUTPUT_DIR / "checkpoints" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    train_loader = build_loader("train")
    val_loader = build_loader("val")

    model = DefectClassifier(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    settings = {
        "model": "resnet18",
        "pretrained_weights": "IMAGENET1K_V1",
        "task": "multi_label_classification",
        "class_order": list(NEU_CLASSES),
        "seed": SEED,
        "max_epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "prediction_threshold": PREDICTION_THRESHOLD,
        "checkpoint_selection": "minimum_validation_loss",
        "image_size": IMAGE_SIZE,
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
        "train_augmentation": "horizontal_and_vertical_flips_p0.5",
        "train_images": len(train_loader.dataset),
        "val_images": len(val_loader.dataset),
        "split_sha256": hashlib.sha256(SPLIT_MANIFEST.read_bytes()).hexdigest(),
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "device": str(device),
        "gpu": (torch.cuda.get_device_name(0) if device.type == "cuda" else None),
    }

    (run_dir / "settings.json").write_text(
        json.dumps(settings, indent=2),
        encoding="utf-8",
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_metrics = None
    epochs_without_improvement = 0
    history = []
    training_start = time.perf_counter()

    print("Device:", device)
    print("Run folder:", run_dir)
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.perf_counter()
        print(f"\nEpoch {epoch}/{EPOCHS}", flush=True)

        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)

        val_metrics = run_epoch(model, val_loader, criterion, device)

        history.append(
            {
                "epoch": epoch,
                "seconds": time.perf_counter() - epoch_start,
                "train": train_metrics,
                "val": val_metrics,
            }
        )

        (run_dir / "history.json").write_text(
            json.dumps(history, indent=2),
            encoding="utf-8",
        )

        print(
            f"Train loss: {train_metrics['loss']:.4f}"
            f" | Val loss: {val_metrics['loss']:.4f}"
        )
        print(
            f"Train macro-F1: {train_metrics['macro_f1']:.4f}"
            f" | Val macro-F1: {val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_metrics = val_metrics
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "settings": settings,
                    "validation_metrics": val_metrics,
                },
                run_dir / "best_model.pt",
            )

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print("Early stopping triggered.")
            break

    duration = time.perf_counter() - training_start

    summary = {
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_metrics": best_metrics,
        "total_training_seconds": duration,
        "test_evaluated": False,
    }

    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    save_learning_curves(history, run_dir / "learning_curves.png")

    print("Best epoch:", best_epoch)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best checkpoint macro-F1: {best_metrics['macro_f1']:.4f}")

    print("\nPer-class validation F1 at the best checkpoint:")
    for name, score in best_metrics["per_class_f1"].items():
        print(f"  {name}: {score:.4f}")

    print(f"\nTraining time: {duration / 60:.1f} minutes")
    print("Saved results:", run_dir)


def train_kolektor_segmentation(
    balanced=False,
    learning_rate=1e-3,
):
    import hashlib
    import json
    import random
    import time
    from datetime import datetime, timezone

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from torch.nn import functional as F

    from config import OUTPUT_DIR
    from datasets.kolektor_sdd2 import (
        build_segmentation_loader,
        KSDD2_MANIFEST,
        SEG_HEIGHT,
        SEG_WIDTH,
        SEG_BATCH_SIZE,
    )
    from models.unet import SmallUNet

    seed = 42
    epochs = 20
    patience = 5
    weight_decay = 1e-4

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = build_segmentation_loader(
        "train",
        balanced=balanced,
    )
    val_loader = build_segmentation_loader("val")

    model = SmallUNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    now = datetime.now(timezone.utc)
    run_dir = (
        OUTPUT_DIR / "checkpoints" / f"kolektor_unet_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    settings = {
        "model": "SmallUNet",
        "dataset": "KolektorSDD2",
        "seed": seed,
        "epochs": epochs,
        "patience": patience,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "optimizer": "AdamW",
        "batch_size": SEG_BATCH_SIZE,
        "height": SEG_HEIGHT,
        "width": SEG_WIDTH,
        "input": "RGB float32 in [0, 1]",
        "mask": "Binary float32: background=0, defect=1",
        "augmentation": "Paired horizontal/vertical flips, p=0.5 each",
        "loss": "BCE mean + mean soft Dice loss on positive images",
        "empty_batch_dice": 0.0,
        "threshold": 0.5,
        "checkpoint_selection": "minimum_validation_loss",
        "metric_resolution": [SEG_HEIGHT, SEG_WIDTH],
        "train_images": len(train_loader.dataset),
        "validation_images": len(val_loader.dataset),
        "manifest_sha256": hashlib.sha256(KSDD2_MANIFEST.read_bytes()).hexdigest(),
        "torch_version": str(torch.__version__),
        "device": str(device),
        "training_sampling": (
            "weighted_with_replacement_expected_50_percent_positive"
            if balanced
            else "shuffle_without_replacement"
        ),
        "training_draws_per_epoch": len(train_loader.dataset),
    }

    (run_dir / "settings.json").write_text(
        json.dumps(settings, indent=2),
        encoding="utf-8",
    )

    def run_epoch(loader, training):
        model.train(training)

        bce_total = 0.0
        dice_loss_total = 0.0
        image_count = 0
        positive_count = 0

        tp = fp = fn = 0
        positive_dice_total = 0.0
        negative_count = 0
        negative_fp_pixels = 0
        negative_pixels = 0

        for batch_number, (images, targets) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(training):
                logits = model(images)
                probabilities = torch.sigmoid(logits)

                bce = F.binary_cross_entropy_with_logits(logits, targets)

                axes = (1, 2, 3)
                target_area = targets.sum(dim=axes)
                positive = target_area > 0
                positive_in_batch = int(positive.sum().item())

                intersection = (probabilities * targets).sum(dim=axes)

                soft_dice = (2 * intersection + 1e-6) / (
                    probabilities.sum(dim=axes) + target_area + 1e-6
                )

                if positive_in_batch:
                    dice_loss = (1 - soft_dice[positive]).mean()
                else:
                    dice_loss = logits.new_zeros(())

                loss = bce + dice_loss

                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite segmentation loss.")

                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=1.0,
                        error_if_nonfinite=True,
                    )
                    optimizer.step()

            # Aggregate BCE over images and Dice loss over positives.
            # This avoids making reported loss depend on how many
            # validation batches contain positive images.
            batch_size = images.size(0)
            image_count += batch_size
            positive_count += positive_in_batch
            bce_total += bce.item() * batch_size
            dice_loss_total += dice_loss.item() * positive_in_batch

            with torch.no_grad():
                predictions = probabilities.detach() >= 0.5
                truth = targets.bool()

                tp += int((predictions & truth).sum().item())
                fp += int((predictions & ~truth).sum().item())
                fn += int((~predictions & truth).sum().item())

                pixel_tp = (predictions & truth).sum(dim=axes).double()
                predicted_area = predictions.sum(dim=axes).double()

                hard_dice = 2 * pixel_tp / (predicted_area + target_area).clamp_min(1)
                positive_dice_total += hard_dice[positive].sum().item()

                negative = ~positive
                negative_count += int(negative.sum().item())
                negative_fp_pixels += int(predictions[negative].sum().item())
                negative_pixels += targets[negative].numel()

            if training and batch_number % 100 == 0:
                print(
                    f"  Batch {batch_number}/{len(loader)} | "
                    f"BCE: {bce_total / image_count:.4f}",
                    flush=True,
                )

        mean_bce = bce_total / image_count
        mean_positive_dice_loss = (
            dice_loss_total / positive_count if positive_count else 0.0
        )

        return {
            "loss": mean_bce + mean_positive_dice_loss,
            "bce": mean_bce,
            "positive_soft_dice_loss": mean_positive_dice_loss,
            "global_dice": (2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0),
            "global_iou": (tp / (tp + fp + fn) if (tp + fp + fn) else 1.0),
            "pixel_precision": tp / (tp + fp) if tp + fp else 0.0,
            "pixel_recall": tp / (tp + fn) if tp + fn else 0.0,
            "positive_image_mean_dice": (
                positive_dice_total / positive_count if positive_count else None
            ),
            "negative_image_fp_pixel_rate": (
                negative_fp_pixels / negative_pixels if negative_pixels else None
            ),
            "positive_images": positive_count,
            "negative_images": negative_count,
            "tp_pixels": tp,
            "fp_pixels": fp,
            "fn_pixels": fn,
        }

    history = []
    best_loss = float("inf")
    best_epoch = None
    best_metrics = None
    stale_epochs = 0
    started = time.perf_counter()

    print(f"Device: {device}")
    print(f"Run folder: {run_dir}")
    print(f"Training images: {len(train_loader.dataset)}")
    print(f"Validation images: {len(val_loader.dataset)}")

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}", flush=True)
        epoch_started = time.perf_counter()

        train_metrics = run_epoch(train_loader, training=True)
        val_metrics = run_epoch(val_loader, training=False)

        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "seconds": time.perf_counter() - epoch_started,
            }
        )

        print(
            f"Train loss: {train_metrics['loss']:.4f} | "
            f"Val loss: {val_metrics['loss']:.4f}"
        )
        print(
            f"Val global Dice: {val_metrics['global_dice']:.4f} | "
            f"Val global IoU: {val_metrics['global_iou']:.4f}"
        )
        print(
            "Val mean Dice on defective images: "
            f"{val_metrics['positive_image_mean_dice']:.4f}"
        )
        print(
            "Val false-positive pixel rate on defect-free images: "
            f"{val_metrics['negative_image_fp_pixel_rate']:.6%}"
        )

        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            best_epoch = epoch
            best_metrics = val_metrics
            stale_epochs = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "settings": settings,
                    "validation_metrics": val_metrics,
                },
                run_dir / "best_model.pt",
            )
        else:
            stale_epochs += 1

        (run_dir / "history.json").write_text(
            json.dumps(history, indent=2),
            encoding="utf-8",
        )

        if stale_epochs >= patience:
            print("Early stopping triggered.")
            break

    summary = {
        "best_epoch": best_epoch,
        "best_validation_metrics": best_metrics,
        "epochs_completed": len(history),
        "training_minutes": (time.perf_counter() - started) / 60,
        "test_evaluated": False,
    }

    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    epoch_numbers = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(
        epoch_numbers,
        [row["train"]["loss"] for row in history],
        label="Train",
    )
    axes[0].plot(
        epoch_numbers,
        [row["val"]["loss"] for row in history],
        label="Validation",
    )
    axes[0].set_title("BCE + positive-image Dice loss")

    axes[1].plot(
        epoch_numbers,
        [row["val"]["global_dice"] for row in history],
        label="Validation global Dice",
    )
    axes[1].plot(
        epoch_numbers,
        [row["val"]["global_iou"] for row in history],
        label="Validation global IoU",
    )
    axes[1].set_title("Foreground segmentation metrics")
    axes[1].set_ylim(0, 1)

    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend()

    fig.tight_layout()
    fig.savefig(
        run_dir / "learning_curves.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation loss: {best_loss:.4f}")
    print(f"Results saved: {run_dir}")
    print("Test split was not loaded or evaluated.")


def train_severstal_classification():
    import hashlib
    import json
    import random
    import time
    from datetime import datetime

    import numpy as np
    import torch
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from config import OUTPUT_DIR
    from datasets.severstal import (
        SEVERSTAL_MANIFEST,
        build_severstal_classification_loader,
    )
    from models.classifier import SeverstalClassifier

    seed = 42
    epochs = 20
    patience = 5
    learning_rate = 1e-4
    weight_decay = 1e-4
    threshold = 0.5

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = build_severstal_classification_loader(
        "train", batch_size=8, augment=True
    )
    val_loader = build_severstal_classification_loader(
        "val", batch_size=8, augment=False
    )

    model = SeverstalClassifier(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    # Initial baseline: ordinary BCE with natural training prevalence.
    criterion = torch.nn.BCEWithLogitsLoss()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = OUTPUT_DIR / "checkpoints" / f"severstal_resnet18_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    settings = {
        "dataset": "Severstal",
        "model": "resnet18",
        "class_order": [1, 2, 3, 4],
        "task": "multi_label_classification",
        "seed": seed,
        "epochs": epochs,
        "patience": patience,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "batch_size": 8,
        "image_height": 128,
        "image_width": 800,
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
        "threshold": threshold,
        "loss": "unweighted BCEWithLogitsLoss",
        "sampler": "natural prevalence, shuffled training",
        "checkpoint_selection": "minimum validation loss",
        "manifest_sha256": hashlib.sha256(SEVERSTAL_MANIFEST.read_bytes()).hexdigest(),
    }

    def save_json(path, content):
        path.write_text(
            json.dumps(content, indent=2),
            encoding="utf-8",
        )

    save_json(run_dir / "settings.json", settings)

    def run_epoch(loader, training):
        model.train(training)

        total_loss = 0.0
        sample_count = 0
        exact_matches = 0

        tp = torch.zeros(4, dtype=torch.int64, device=device)
        fp = torch.zeros_like(tp)
        fn = torch.zeros_like(tp)

        with torch.set_grad_enabled(training):
            for batch_index, batch in enumerate(loader, start=1):
                images = batch["image"].to(device, non_blocking=True)
                targets = batch["target"].to(device, non_blocking=True)

                if training:
                    optimizer.zero_grad(set_to_none=True)

                logits = model(images)
                loss = criterion(logits, targets)

                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss encountered.")

                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=1.0,
                        error_if_nonfinite=True,
                    )
                    optimizer.step()

                batch_size = images.shape[0]
                total_loss += loss.item() * batch_size
                sample_count += batch_size

                predicted = torch.sigmoid(logits.detach()) >= threshold
                truth = targets.bool()

                tp += (predicted & truth).sum(dim=0)
                fp += (predicted & ~truth).sum(dim=0)
                fn += (~predicted & truth).sum(dim=0)
                exact_matches += int((predicted == truth).all(dim=1).sum().item())

                if training and batch_index % 200 == 0:
                    print(
                        f"  Batch {batch_index}/{len(loader)}"
                        f" | Running loss: {total_loss / sample_count:.4f}",
                        flush=True,
                    )

        tp = tp.cpu().numpy().astype(np.float64)
        fp = fp.cpu().numpy().astype(np.float64)
        fn = fn.cpu().numpy().astype(np.float64)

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

        micro_denominator = 2 * tp.sum() + fp.sum() + fn.sum()
        micro_f1 = float(2 * tp.sum() / micro_denominator) if micro_denominator else 0.0

        return {
            "loss": total_loss / sample_count,
            "macro_f1": float(f1.mean()),
            "micro_f1": micro_f1,
            "exact_match_accuracy": exact_matches / sample_count,
            "samples": sample_count,
            "per_class": {
                str(class_id): {
                    "precision": float(precision[index]),
                    "recall": float(recall[index]),
                    "f1": float(f1[index]),
                    "tp": int(tp[index]),
                    "fp": int(fp[index]),
                    "fn": int(fn[index]),
                    "support": int(tp[index] + fn[index]),
                }
                for index, class_id in enumerate((1, 2, 3, 4))
            },
        }

    print(f"Device: {device}")
    print(f"Run folder: {run_dir}")
    print(f"Training images: {len(train_loader.dataset)}")
    print(f"Validation images: {len(val_loader.dataset)}")

    history = []
    best_loss = float("inf")
    best_epoch = None
    best_metrics = None
    stale_epochs = 0
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}", flush=True)

        train_metrics = run_epoch(train_loader, training=True)
        val_metrics = run_epoch(val_loader, training=False)

        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }
        )
        save_json(run_dir / "history.json", history)

        print(
            f"Train loss: {train_metrics['loss']:.4f}"
            f" | Val loss: {val_metrics['loss']:.4f}"
        )
        print(
            f"Train macro-F1: {train_metrics['macro_f1']:.4f}"
            f" | Val macro-F1: {val_metrics['macro_f1']:.4f}"
        )
        print(
            f"Val micro-F1: {val_metrics['micro_f1']:.4f}"
            f" | Val exact-match accuracy: "
            f"{val_metrics['exact_match_accuracy']:.4f}"
        )

        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            best_epoch = epoch
            best_metrics = val_metrics
            stale_epochs = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "settings": settings,
                    "validation_metrics": val_metrics,
                },
                run_dir / "best_model.pt",
            )

        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            print("Early stopping triggered.")
            break

    training_minutes = (time.perf_counter() - started) / 60

    summary = {
        "best_epoch": best_epoch,
        "best_validation_metrics": best_metrics,
        "epochs_completed": len(history),
        "training_minutes": training_minutes,
        "test_evaluated": False,
    }
    save_json(run_dir / "summary.json", summary)

    epoch_numbers = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for split, display_name in (("train", "Train"), ("val", "Validation")):
        axes[0].plot(
            epoch_numbers,
            [row[split]["loss"] for row in history],
            label=display_name,
        )
        axes[1].plot(
            epoch_numbers,
            [row[split]["macro_f1"] for row in history],
            label=display_name,
        )

    axes[0].set_title("Binary cross-entropy loss")
    axes[0].set_ylabel("Loss")
    axes[1].set_title("Macro-F1 at threshold 0.5")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0, 1)

    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.axvline(best_epoch, color="grey", linestyle="--", alpha=0.7)
        axis.grid(alpha=0.25)
        axis.legend()

    fig.tight_layout()
    fig.savefig(run_dir / "learning_curves.png", dpi=150)
    plt.close(fig)

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_loss:.4f}")
    print(f"Best checkpoint macro-F1: {best_metrics['macro_f1']:.4f}")

    print("\nPer-class validation metrics at the best checkpoint:")
    for class_id, metrics in best_metrics["per_class"].items():
        print(
            f"  Class {class_id}"
            f" | Precision: {metrics['precision']:.4f}"
            f" | Recall: {metrics['recall']:.4f}"
            f" | F1: {metrics['f1']:.4f}"
        )

    print(f"\nTraining time: {training_minutes:.1f} minutes")
    print(f"Results saved: {run_dir}")
    print("Test split was not loaded or evaluated.")


def train_gc10_detection(
    epochs=20,
    batch_size=2,
    learning_rate=1e-4,
    patience=5,
):
    """Train GC10 detection; select by validation mAP@0.50:0.95."""
    import hashlib
    import json
    import random
    import time
    from datetime import datetime

    import numpy as np
    import torch
    import torchvision
    import torchmetrics

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from config import PROJECT_ROOT, OUTPUT_DIR
    from datasets.gc10_det import (
        GC10DetectionDataset,
        build_gc10_loader,
    )
    from models.detectors import build_gc10_detector, GC10_CLASSES
    from engine.evaluate import evaluate_gc10_loader
    from torchmetrics.detection.mean_ap import MeanAveragePrecision

    if epochs < 1 or batch_size < 1 or patience < 1:
        raise ValueError("Epochs, batch size and patience must be positive.")
    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    # Check metric dependencies before starting a lengthy training run.
    MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        class_metrics=True,
        backend="pycocotools",
    )

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest_path = PROJECT_ROOT / "data" / "splits" / "gc10_det" / "manifest.json"
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    train_loader = build_gc10_loader(split="train", batch_size=batch_size, augment=True)
    val_loader = build_gc10_loader(split="val", batch_size=batch_size, augment=False)

    model = build_gc10_detector(pretrained=True).to(device)

    # Retain low-scoring candidates for AP evaluation.
    # A separate display threshold can be chosen later on validation.
    model.roi_heads.score_thresh = 0.001

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=1e-4,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = OUTPUT_DIR / "checkpoints" / f"gc10_fasterrcnn_mobilenet_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    settings = {
        "dataset": "GC10-DET",
        "task": "object_detection",
        "model": "fasterrcnn_mobilenet_v3_large_fpn",
        "initial_weights": "COCO_V1",
        "class_order": list(range(1, 11)),
        "class_names": list(GC10_CLASSES),
        "background_id": 0,
        "manifest_sha256": manifest_hash,
        "box_policy": GC10DetectionDataset.BOX_POLICY,
        "difficult_policy": (
            "Retain difficult objects as ordinary targets; "
            "no VOC difficult-object exclusion."
        ),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": 1e-4,
        "patience": patience,
        "checkpoint_selection": "maximum validation map_50_95",
        "min_size": list(model.transform.min_size),
        "max_size": model.transform.max_size,
        "normalization_mean": model.transform.image_mean,
        "normalization_std": model.transform.image_std,
        "evaluation_score_threshold": model.roi_heads.score_thresh,
        "nms_threshold": model.roi_heads.nms_thresh,
        "max_detections_per_image": model.roi_heads.detections_per_img,
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "torchmetrics_version": str(torchmetrics.__version__),
    }

    def save_json(filename, payload):
        (run_dir / filename).write_text(
            json.dumps(payload, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    def save_plot(rows):
        epoch_numbers = [row["epoch"] for row in rows]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(
            epoch_numbers,
            [row["train_loss"] for row in rows],
            label="Training loss",
        )
        axes[0].set_title("Detection training loss")
        axes[0].set_ylabel("Sum of four detector losses")

        for key, label in (
            ("map", "Validation mAP@0.50:0.95"),
            ("map_50", "Validation mAP@0.50"),
        ):
            axes[1].plot(
                epoch_numbers,
                [row["validation"][key] for row in rows],
                label=label,
            )

        axes[1].set_title("Validation bounding-box metrics")
        axes[1].set_ylim(0, 1)
        axes[1].set_ylabel("Score")

        for axis in axes:
            axis.set_xlabel("Epoch")
            axis.grid(alpha=0.25)
            axis.legend()

        fig.tight_layout()
        fig.savefig(run_dir / "learning_curves.png", dpi=160)
        plt.close(fig)

    save_json("settings.json", settings)
    print(f"Device: {device}")
    print(f"Run folder: {run_dir}")
    print(f"Training images: {len(train_loader.dataset)}")
    print(f"Validation images: {len(val_loader.dataset)}")
    print("Checkpoint selection: validation mAP@0.50:0.95")

    best_map = -1.0
    best_epoch = None
    best_metrics = None
    stale_epochs = 0
    history = []
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != manifest_hash:
            raise RuntimeError("Split manifest changed during training.")

        model.train()
        loss_sum = 0.0
        samples = 0
        component_sums = {}

        print(f"\nEpoch {epoch}/{epochs}", flush=True)

        for batch_index, (images, targets) in enumerate(train_loader, 1):
            images = [image.to(device) for image in images]
            targets = [
                {
                    "boxes": target["boxes"].to(device),
                    "labels": target["labels"].to(device),
                }
                for target in targets
            ]

            optimizer.zero_grad(set_to_none=True)
            losses = model(images, targets)
            loss = sum(losses.values())

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch}, " f"batch {batch_index}"
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
                error_if_nonfinite=True,
            )
            optimizer.step()

            count = len(images)
            samples += count
            loss_sum += loss.item() * count

            for name, value in losses.items():
                component_sums[name] = (
                    component_sums.get(name, 0.0) + value.item() * count
                )

            if batch_index % 100 == 0:
                print(
                    f"  Batch {batch_index}/{len(train_loader)}"
                    f" | Running loss: {loss_sum / samples:.4f}",
                    flush=True,
                )

        metrics = evaluate_gc10_loader(model, val_loader, device)
        train_loss = loss_sum / samples

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_loss_components": {
                    key: value / samples for key, value in component_sums.items()
                },
                "validation": metrics,
            }
        )

        print(f"Train loss: {train_loss:.4f}")
        print(
            f"Val mAP@0.50:0.95: {metrics['map']:.4f}"
            f" | Val mAP@0.50: {metrics['map_50']:.4f}"
            f" | Val AR@100: {metrics['mar_100']:.4f}"
        )

        if metrics["map"] > best_map:
            best_map = metrics["map"]
            best_epoch = epoch
            best_metrics = metrics
            stale_epochs = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "settings": settings,
                    "validation_metrics": metrics,
                },
                run_dir / "best_model.pt",
            )
        else:
            stale_epochs += 1

        save_json("history.json", history)
        save_json(
            "summary.json",
            {
                "best_epoch": best_epoch,
                "best_validation_metrics": best_metrics,
                "epochs_completed": epoch,
                "training_minutes": (time.perf_counter() - start) / 60,
                "test_evaluated": False,
            },
        )
        save_plot(history)

        if stale_epochs >= patience:
            print("Early stopping triggered.")
            break

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation mAP@0.50:0.95: {best_map:.4f}")
    print(f"Results saved: {run_dir}")
    print("Test split was not loaded or evaluated.")
    return run_dir


def severstal_segmentation_loss(logits, targets):
    """Equal BCE and soft Dice; absent batch classes use BCE only."""
    from torch.nn import functional as F

    if logits.shape != targets.shape or logits.shape[1] != 4:
        raise ValueError("Expected matching [B, 4, H, W] tensors.")
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    scores = logits.sigmoid()
    axes = (0, 2, 3)
    target_sum = targets.sum(dim=axes)
    present = target_sum > 0
    dice = (2 * (scores * targets).sum(dim=axes) + 1e-6) / (
        scores.sum(dim=axes) + target_sum + 1e-6
    )
    dice_loss = (1 - dice[present]).mean() if present.any() else logits.sum() * 0
    return 0.5 * bce + 0.5 * dice_loss


def evaluate_severstal_segmentation_loader(model, loader, device, threshold=0.5):
    """Pool pixel counts across the entire supplied split, then average classes.

    Images with empty masks still contribute false-positive pixels.
    This is dataset-pooled macro Dice, not competition image-averaged Dice.
    """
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
                raise RuntimeError("Non-finite validation output/loss.")
            predicted = logits.sigmoid() >= threshold
            truth = masks.bool()
            axes = (0, 2, 3)
            counts[0] += (predicted & truth).sum(dim=axes)
            counts[1] += (predicted & ~truth).sum(dim=axes)
            counts[2] += (~predicted & truth).sum(dim=axes)
            image_count += images.shape[0]
            loss_sum += loss.item() * images.shape[0]
            if step % 100 == 0:
                print(f"  Validation {step}/{len(loader)}", flush=True)
    if not image_count:
        raise ValueError("Empty validation loader.")
    tp, fp, fn = counts.cpu().tolist()
    dice, iou = [], []
    for c in range(4):
        if tp[c] + fn[c] == 0:
            raise ValueError(f"Validation has no positive pixels for class {c + 1}.")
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


def train_severstal_segmentation(
    epochs=20,
    batch_size=2,
    learning_rate=1e-3,
    patience=5,
):
    """Train the four-channel SmallUNet using existing fixed splits."""
    import math
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from datasets.severstal import (
        build_severstal_loader,
        SEVERSTAL_MANIFEST,
        HEIGHT,
        WIDTH,
    )
    from models.unet import SmallUNet

    if any(type(v) is not int or v < 1 for v in (epochs, batch_size, patience)):
        raise ValueError("Epochs, batch size and patience must be positive integers.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = build_severstal_loader("train", batch_size, augment=True)
    val_loader = build_severstal_loader("val", batch_size, augment=False)
    if not len(train_loader.dataset) or not len(val_loader.dataset):
        raise ValueError("Training and validation splits must be nonempty.")

    manifest_bytes = SEVERSTAL_MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    train_records = train_loader.dataset.records
    val_records = val_loader.dataset.records
    for field in ("image_id", "image_sha256"):
        if {r[field] for r in train_records} & {r[field] for r in val_records}:
            raise ValueError(f"Training/validation overlap: {field}")
    for class_id in (1, 2, 3, 4):
        for records in (train_records, val_records):
            if not any(class_id in r["labels"] for r in records):
                raise ValueError(f"A split is missing class {class_id}.")

    model = SmallUNet(out_channels=4).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )
    run_dir = (
        OUTPUT_DIR
        / "checkpoints"
        / (f"severstal_unet_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}")
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    settings = {
        "dataset": "Severstal",
        "task": "segmentation",
        "model": "SmallUNet",
        "out_channels": 4,
        "class_order": [1, 2, 3, 4],
        "height": HEIGHT,
        "width": WIDTH,
        "seed": 42,
        "epochs": epochs,
        "batch_size": batch_size,
        "patience": patience,
        "learning_rate": learning_rate,
        "weight_decay": 1e-4,
        "optimizer": "AdamW",
        "precision": "float32",
        "threshold": 0.5,
        "preprocessing": "RGB float32 / 255; full resolution; no normalization",
        "augmentation": "independent horizontal/vertical flips, each p=0.5",
        "loss": "0.5 BCE + 0.5 batch-pooled soft Dice over target-present classes",
        "selection_metric": "validation dataset-pooled macro Dice at threshold 0.5",
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "csv_sha256": manifest["csv_sha256"],
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "training_images": len(train_records),
        "validation_images": len(val_records),
    }

    def save_json(filename, value):
        path = run_dir / filename
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
        )
        temporary.replace(path)

    save_json("settings.json", settings)
    print(f"Device: {device}\nRun folder: {run_dir}", flush=True)
    print(
        f"Training images: {len(train_records)} | Validation images: {len(val_records)}"
    )
    history, best_score, best_epoch, stale = [], -1.0, 0, 0
    started = time.perf_counter()
    best_metrics = None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, seen = 0.0, 0
        print(f"\nEpoch {epoch}/{epochs}", flush=True)
        for step, batch in enumerate(train_loader, 1):
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = severstal_segmentation_loss(logits, masks)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError("Non-finite training output/loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0, error_if_nonfinite=True
            )
            optimizer.step()
            total_loss += loss.item() * images.shape[0]
            seen += images.shape[0]
            if step % 200 == 0:
                print(
                    f"  Batch {step}/{len(train_loader)} | Loss: {total_loss / seen:.4f}",
                    flush=True,
                )
        metrics = evaluate_severstal_segmentation_loader(model, val_loader, device)
        history.append(
            {"epoch": epoch, "train_loss": total_loss / seen, "validation": metrics}
        )
        print(f"Train loss: {total_loss / seen:.4f} | Val loss: {metrics['loss']:.4f}")
        print(
            f"Val macro Dice: {metrics['macro_dice']:.4f} | IoU: {metrics['macro_iou']:.4f}"
        )
        for c, (dice, iou) in enumerate(
            zip(metrics["per_class_dice"], metrics["per_class_iou"]), 1
        ):
            print(f"  Class {c}: Dice={dice:.4f} | IoU={iou:.4f}")
        if metrics["macro_dice"] > best_score:
            best_score, best_epoch, best_metrics = metrics["macro_dice"], epoch, metrics
            stale = 0
            temporary = run_dir / "best_model.pt.tmp"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "settings": settings,
                    "validation_metrics": metrics,
                },
                temporary,
            )
            temporary.replace(run_dir / "best_model.pt")
        else:
            stale += 1
        save_json("history.json", history)
        save_json(
            "summary.json",
            {
                "best_epoch": best_epoch,
                "best_validation_metrics": best_metrics,
                "epochs_completed": epoch,
                "training_minutes": (time.perf_counter() - started) / 60,
                "test_evaluated": False,
            },
        )
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        x = [h["epoch"] for h in history]
        axes[0].plot(x, [h["train_loss"] for h in history], label="Train")
        axes[0].plot(x, [h["validation"]["loss"] for h in history], label="Validation")
        axes[0].set_title("BCE + soft Dice loss")
        for key in ("macro_dice", "macro_iou"):
            axes[1].plot(x, [h["validation"][key] for h in history], label=key)
        axes[1].set_ylim(0, 1)
        axes[1].set_title("Validation pixel metrics")
        for axis in axes:
            axis.set_xlabel("Epoch")
            axis.legend()
        fig.tight_layout()
        fig.savefig(run_dir / "learning_curves.png", dpi=150)
        plt.close(fig)
        if stale >= patience:
            print("Early stopping triggered.")
            break
    print(f"\nBest epoch: {best_epoch} | Validation macro Dice: {best_score:.4f}")
    print(f"Results saved: {run_dir}")
    print("Test split was not loaded or evaluated.")
    return run_dir


def train_mvtec_autoencoder(
    category="carpet",
    epochs=50,
    batch_size=8,
    learning_rate=1e-3,
    patience=10,
):
    """Select the checkpoint using normal-validation reconstruction MSE."""
    import hashlib
    import json
    import math
    import time
    from datetime import datetime, timezone

    import torch
    from torch import nn

    from config import OUTPUT_DIR
    from datasets.mvtec_ad import (
        build_mvtec_normal_loader,
        MVTEC_MANIFEST,
    )
    from models.autoencoder import MVTecAutoencoder

    if any(type(v) is not int or v < 1 for v in (epochs, batch_size, patience)):
        raise ValueError("Epochs, batch size and patience must be positive integers.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive.")

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = build_mvtec_normal_loader(
        category=category,
        split="train",
        batch_size=batch_size,
        image_size=256,
    )
    val_loader = build_mvtec_normal_loader(
        category=category,
        split="val",
        batch_size=batch_size,
        image_size=256,
    )

    for field in ("image_id", "image_sha256"):
        train_values = {record[field] for record in train_loader.dataset.records}
        val_values = {record[field] for record in val_loader.dataset.records}
        if train_values & val_values:
            raise ValueError(f"Train/validation overlap: {field}")

    model = MVTecAutoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    run_dir = (
        OUTPUT_DIR
        / "checkpoints"
        / (
            f"mvtec_{category}_autoencoder_"
            f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}"
        )
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    settings = {
        "dataset": "MVTec AD",
        "category": category,
        "model": "MVTecAutoencoder",
        "seed": 42,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "patience": patience,
        "image_size": 256,
        "preprocessing": "RGB / 255; INTER_AREA resize to 256x256",
        "augmentation": None,
        "optimizer": "Adam",
        "loss": "mean squared reconstruction error",
        "selection_metric": "minimum normal-validation MSE",
        "training_images": len(train_loader.dataset),
        "validation_images": len(val_loader.dataset),
        "manifest_sha256": hashlib.sha256(MVTEC_MANIFEST.read_bytes()).hexdigest(),
        "torch_version": str(torch.__version__),
        "threshold_calibrated": False,
        "test_evaluated": False,
    }

    def save_json(filename, value):
        path = run_dir / filename
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(value, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        temporary.replace(path)

    def run_loader(loader, training):
        model.train(training)
        total_loss = 0.0
        samples = 0

        with torch.set_grad_enabled(training):
            for batch in loader:
                images = batch["image"].to(device)
                if training:
                    optimizer.zero_grad(set_to_none=True)

                reconstructed = model(images)
                if reconstructed.shape != images.shape:
                    raise RuntimeError("Reconstruction shape mismatch.")

                loss = criterion(reconstructed, images)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite reconstruction loss.")

                if training:
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        model.parameters(),
                        5.0,
                        error_if_nonfinite=True,
                    )
                    optimizer.step()

                total_loss += loss.item() * images.shape[0]
                samples += images.shape[0]

        if samples == 0:
            raise ValueError("Empty loader.")
        return total_loss / samples

    save_json("settings.json", settings)
    print(f"Device: {device}")
    print(f"Category: {category}")
    print(
        f"Normal training images: {len(train_loader.dataset)} | "
        f"Normal validation images: {len(val_loader.dataset)}"
    )
    print(f"Run folder: {run_dir}", flush=True)

    history = []
    best_loss = float("inf")
    best_epoch = 0
    stale = 0
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss = run_loader(train_loader, training=True)
        val_loss = run_loader(val_loader, training=False)

        history.append(
            {
                "epoch": epoch,
                "train_mse": train_loss,
                "val_mse": val_loss,
            }
        )

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train MSE: {train_loss:.8f} | "
            f"Val MSE: {val_loss:.8f}",
            flush=True,
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            stale = 0

            temporary = run_dir / "best_model.pt.tmp"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "settings": settings,
                    "validation_mse": val_loss,
                },
                temporary,
            )
            temporary.replace(run_dir / "best_model.pt")
        else:
            stale += 1

        save_json("history.json", history)
        save_json(
            "summary.json",
            {
                "category": category,
                "best_epoch": best_epoch,
                "best_validation_mse": best_loss,
                "epochs_completed": epoch,
                "training_minutes": (time.perf_counter() - started) / 60,
                "threshold_calibrated": False,
                "test_evaluated": False,
            },
        )

        if stale >= patience:
            print("Early stopping triggered.")
            break

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best normal-validation MSE: {best_loss:.8f}")
    print(f"Results saved: {run_dir}")
    print("No anomalous images or test images were loaded.")
    return run_dir


"""NEU RetinaNet baseline training and shared validation evaluation."""
import math

import torchmetrics
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from config import OUTPUT_DIR, SPLIT_MANIFEST, NEU_CLASSES, SEED
from datasets.neu_det import build_neu_detection_loader
from models.detectors import build_neu_retinanet


def make_detection_metric():
    return MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        class_metrics=True,
        backend="pycocotools",
        max_detection_thresholds=[1, 10, 100],
    )


@torch.inference_mode()
def evaluate_neu_detection_loader(model, loader, device):
    model.eval()
    metric = make_detection_metric()
    images_seen = 0
    for images, targets in loader:
        predictions = model([image.to(device) for image in images])
        cleaned = []
        for prediction in predictions:
            if not all(
                torch.isfinite(prediction[k]).all() for k in ("boxes", "scores")
            ):
                raise RuntimeError("Non-finite validation predictions")
            labels = prediction["labels"]
            if not ((labels >= 0) & (labels <= len(NEU_CLASSES))).all():
                raise RuntimeError("Invalid prediction label")
            keep = labels > 0
            cleaned.append(
                {
                    key: prediction[key][keep].detach().cpu()
                    for key in ("boxes", "scores", "labels")
                }
            )
        metric.update(
            cleaned,
            [
                {
                    key: target[key].cpu()
                    for key in ("boxes", "labels", "area", "iscrowd")
                }
                for target in targets
            ],
        )
        images_seen += len(images)
    if images_seen != len(loader.dataset) or not images_seen:
        raise RuntimeError("Incomplete evaluation")
    raw = metric.compute()
    report = {key: float(raw[key]) for key in ("map", "map_50", "map_75", "mar_100")}
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in report.values()):
        raise RuntimeError(f"Invalid detection metrics: {report}")
    report["images"] = images_seen
    report["per_class"] = {
        NEU_CLASSES[int(label) - 1]: {
            "class_id": int(label),
            "map": float(ap),
            "mar_100": float(ar),
        }
        for label, ap, ar in zip(
            raw["classes"].reshape(-1).tolist(),
            raw["map_per_class"].reshape(-1).tolist(),
            raw["mar_100_per_class"].reshape(-1).tolist(),
        )
    }
    return report


def _verify_sources(dataset):
    if (
        hashlib.sha256(SPLIT_MANIFEST.read_bytes()).hexdigest()
        != dataset.manifest_sha256
    ):
        raise RuntimeError("Split manifest changed")
    digest = hashlib.sha256()
    for record in dataset.records:
        image_id = record["image_id"]
        path = dataset.raw_dataset.annotation_files[dataset.index_by_id[image_id]]
        digest.update(image_id.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != dataset.annotations_sha256:
        raise RuntimeError("XML annotations changed")


def train_neu_retinanet(epochs=20, batch_size=2, learning_rate=1e-4, patience=5):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if any(type(v) is not int or v < 1 for v in (epochs, batch_size, patience)):
        raise ValueError("Epochs, batch_size and patience must be positive integers")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Invalid learning rate")
    make_detection_metric()  # Fail early if metric dependencies are absent.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = build_neu_detection_loader("train", batch_size)
    val_loader = build_neu_detection_loader("val", batch_size)
    for loader in (train_loader, val_loader):
        present = {label for r in loader.dataset.records for label in r["labels"]}
        if present != set(NEU_CLASSES):
            raise ValueError("A development split is missing a class")

    model = build_neu_retinanet(pretrained=True).to(device)
    model.score_thresh = 0.001  # Retain low-score candidates for AP.
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=1e-4,
    )
    run = (
        OUTPUT_DIR
        / "checkpoints"
        / (f"neu_retinanet_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}")
    )
    run.mkdir(parents=True, exist_ok=False)
    settings = {
        "dataset": "NEU-DET",
        "model": "retinanet_resnet50_fpn_v2",
        "weights": "RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1",
        "class_order": list(NEU_CLASSES),
        "class_to_id": {name: i + 1 for i, name in enumerate(NEU_CLASSES)},
        "num_classes": 7,
        "background_slot": 0,
        "seed": SEED,
        "epochs": epochs,
        "batch_size": batch_size,
        "patience": patience,
        "learning_rate": learning_rate,
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "gradient_clip_norm": 5.0,
        "precision": "float32",
        "tf32": False,
        "min_size": 320,
        "max_size": 320,
        "score_threshold_for_ap": 0.001,
        "nms_threshold": 0.5,
        "detections_per_image": 100,
        "topk_candidates": model.topk_candidates,
        "batchnorm": "running statistics frozen after every model.train()",
        "trainable_backbone": "layer2, layer3, layer4; FPN and heads trainable",
        "preprocessing": "RGB /255; detector handles resize and ImageNet normalization",
        "augmentation": "none",
        "box_policy": "XML xyxy preserved",
        "selection_metric": "validation mAP@0.50:0.95",
        "manifest_sha256": train_loader.dataset.manifest_sha256,
        "train_annotations_sha256": train_loader.dataset.annotations_sha256,
        "val_annotations_sha256": val_loader.dataset.annotations_sha256,
        "training_images": len(train_loader.dataset),
        "validation_images": len(val_loader.dataset),
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "torchmetrics_version": str(torchmetrics.__version__),
    }

    def save_json(name, value):
        path = run / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
        )
        temporary.replace(path)

    save_json("settings.json", settings)
    print(f"Device: {device}\nRun folder: {run}", flush=True)
    print(
        f"Training images: {len(train_loader.dataset)} | Validation images: {len(val_loader.dataset)}"
    )
    history, best_map, best_epoch, best_metrics, stale = [], -1.0, 0, None, 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        _verify_sources(train_loader.dataset)
        _verify_sources(val_loader.dataset)
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        totals, seen = {}, 0
        print(f"\nEpoch {epoch}/{epochs}", flush=True)
        for step, (images, targets) in enumerate(train_loader, 1):
            images = [image.to(device) for image in images]
            targets = [
                {k: t[k].to(device) for k in ("boxes", "labels")} for t in targets
            ]
            optimizer.zero_grad(set_to_none=True)
            losses = model(images, targets)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0, error_if_nonfinite=True
            )
            optimizer.step()
            seen += len(images)
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + value.item() * len(images)
            if step % 100 == 0 or step == len(train_loader):
                print(
                    f"  Batch {step}/{len(train_loader)} | Loss: {sum(totals.values())/seen:.4f}",
                    flush=True,
                )
        metrics = evaluate_neu_detection_loader(model, val_loader, device)
        train_loss = sum(totals.values()) / seen
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_loss_components": {k: v / seen for k, v in totals.items()},
                "validation": metrics,
            }
        )
        print(
            f"Val mAP@0.50:0.95: {metrics['map']:.4f} | mAP@0.50: {metrics['map_50']:.4f}",
            flush=True,
        )
        if metrics["map"] > best_map:
            best_map, best_epoch, best_metrics, stale = (
                metrics["map"],
                epoch,
                metrics,
                0,
            )
            temporary = run / "best_model.pt.tmp"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "settings": settings,
                    "validation_metrics": metrics,
                },
                temporary,
            )
            temporary.replace(run / "best_model.pt")
        else:
            stale += 1
        save_json("history.json", history)
        save_json(
            "summary.json",
            {
                "best_epoch": best_epoch,
                "best_validation_metrics": best_metrics,
                "epochs_completed": epoch,
                "training_minutes": (time.perf_counter() - started) / 60,
                "test_evaluated": False,
            },
        )
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        x = [r["epoch"] for r in history]
        axes[0].plot(x, [r["train_loss"] for r in history])
        axes[0].set_title("Training loss")
        for key in ("map", "map_50"):
            axes[1].plot(x, [r["validation"][key] for r in history], label=key)
        axes[1].set_ylim(0, 1)
        axes[1].legend()
        axes[1].set_title("Validation detection AP")
        for axis in axes:
            axis.set_xlabel("Epoch")
        fig.tight_layout()
        fig.savefig(run / "learning_curves.png", dpi=150)
        plt.close(fig)
        if stale >= patience:
            print("Early stopping triggered.")
            break
    print(f"\nBest epoch: {best_epoch} | Best validation mAP: {best_map:.4f}")
    print(f"Results saved: {run}")
    print("Test images were not loaded or evaluated.")
    return run


if __name__ == "__main__":
    train()
