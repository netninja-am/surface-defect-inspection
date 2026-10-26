"""
Training pipeline for Surface Defect Object Detection.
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
from data.prepare_data import CLASSES
from vision.detection.model import DefectDetector, DetectionLoss


def train_detector(
    epochs: int = 12,
    batch_size: int = 8,
    lr: float = 1e-3,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    save_dir: str = "weights",
    results_dir: str = "results",
) -> Dict[str, object]:
    print(f"--> Initializing Defect Detection training on {device}...")
    loaders = get_dataloaders(task="detection", batch_size=batch_size)
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    model = DefectDetector(num_classes=len(CLASSES), grid_size=12).to(device)
    criterion = DetectionLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_weights_path = Path(save_dir) / "detector_best.pt"
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    (Path(results_dir) / "metrics").mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_batches = 0

        for images, targets in train_loader:
            images = torch.stack(images).to(device)
            conf_pred, cls_pred, box_pred = model(images)
            loss = criterion(conf_pred, cls_pred, box_pred, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            total_batches += 1

        scheduler.step()
        train_loss = running_loss / max(1, total_batches)

        # Validation
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for images, targets in val_loader:
                images = torch.stack(images).to(device)
                conf_pred, cls_pred, box_pred = model(images)
                loss = criterion(conf_pred, cls_pred, box_pred, targets)
                val_loss += loss.item()
                val_batches += 1

        val_loss /= max(1, val_batches)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"Epoch [{epoch:02d}/{epochs:02d}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_weights_path)

    torch.save(model.state_dict(), Path(save_dir) / "detector_final.pt")

    metrics_file = Path(results_dir) / "metrics" / "detection_metrics.json"
    result_data = {
        "best_val_loss": float(best_val_loss),
        "history": history,
    }
    with open(metrics_file, "w") as f:
        json.dump(result_data, f, indent=2)

    print(f"Detection training finished. Best Val Loss: {best_val_loss:.4f}.")
    return result_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_detector(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

