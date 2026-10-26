"""
Training and evaluation pipeline for Surface Defect Segmentation (U-Net).
"""

import sys
import json
import argparse
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from data.dataset import get_dataloaders
from vision.segmentation.model import DefectUNet, CombinedBCEDiceLoss, compute_segmentation_metrics


def train_segmenter(
    epochs: int = 12,
    batch_size: int = 8,
    lr: float = 1e-3,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    save_dir: str = "weights",
    results_dir: str = "results",
) -> Dict[str, object]:
    print(f"--> Initializing Defect Segmentation training on {device}...")
    loaders = get_dataloaders(task="segmentation", batch_size=batch_size)
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    test_loader = loaders["test"]

    model = DefectUNet(in_channels=3, out_channels=1).to(device)
    criterion = CombinedBCEDiceLoss(bce_weight=0.4, dice_weight=0.6)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "val_iou": [], "val_dice": []}
    best_val_dice = 0.0
    best_weights_path = Path(save_dir) / "segmenter_best.pt"
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    (Path(results_dir) / "metrics").mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_batches = 0

        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            total_batches += 1

        scheduler.step()
        train_loss = running_loss / max(1, total_batches)

        # Validation
        model.eval()
        val_loss = 0.0
        val_iou = 0.0
        val_dice = 0.0
        val_batches = 0

        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                loss = criterion(logits, masks)

                val_loss += loss.item()
                metrics = compute_segmentation_metrics(logits, masks)
                val_iou += metrics["iou"]
                val_dice += metrics["dice"]
                val_batches += 1

        val_loss /= max(1, val_batches)
        val_iou /= max(1, val_batches)
        val_dice /= max(1, val_batches)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_iou"].append(val_iou)
        history["val_dice"].append(val_dice)

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} IoU: {val_iou*100:5.1f}% Dice: {val_dice*100:5.1f}%"
        )

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), best_weights_path)

    # Save final model
    torch.save(model.state_dict(), Path(save_dir) / "segmenter_final.pt")

    # Test evaluation
    if best_weights_path.exists():
        model.load_state_dict(torch.load(best_weights_path, weights_only=True))

    model.eval()
    test_iou = 0.0
    test_dice = 0.0
    test_batches = 0
    with torch.no_grad():
        for images, masks in test_loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            metrics = compute_segmentation_metrics(logits, masks)
            test_iou += metrics["iou"]
            test_dice += metrics["dice"]
            test_batches += 1

    test_iou /= max(1, test_batches)
    test_dice /= max(1, test_batches)

    metrics_file = Path(results_dir) / "metrics" / "segmentation_metrics.json"
    result_data = {
        "best_val_dice": float(best_val_dice),
        "test_iou": float(test_iou),
        "test_dice": float(test_dice),
        "history": history,
    }
    with open(metrics_file, "w") as f:
        json.dump(result_data, f, indent=2)

    print(f"Segmentation training finished. Test IoU: {test_iou*100:.2f}%, Test Dice: {test_dice*100:.2f}%.")
    return result_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_segmenter(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

