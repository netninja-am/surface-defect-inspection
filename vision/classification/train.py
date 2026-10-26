"""
Training and evaluation pipeline for Surface Defect Classification.
"""

import os
import sys
import json
import argparse
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import classification_report, confusion_matrix

from data.dataset import get_dataloaders
from data.prepare_data import CLASSES
from vision.classification.model import DefectClassifier


def train_classifier(
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    save_dir: str = "weights",
    results_dir: str = "results",
) -> Dict[str, object]:
    """
    Executes training loop with cosine annealing scheduling, early evaluation,
    and checkpoint saving.
    """
    print(f"--> Initializing Defect Classification training on {device}...")
    loaders = get_dataloaders(task="classification", batch_size=batch_size)
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    test_loader = loaders["test"]

    model = DefectClassifier(num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_weights_path = Path(save_dir) / "classifier_best.pt"
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    (Path(results_dir) / "metrics").mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        train_loss = running_loss / total
        train_acc = correct / total

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                preds = torch.argmax(outputs, dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss / val_total
        val_acc = val_correct / val_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:5.1f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:5.1f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_weights_path)

    # Save final model weights
    final_weights_path = Path(save_dir) / "classifier_final.pt"
    torch.save(model.state_dict(), final_weights_path)

    # Test evaluation
    if best_weights_path.exists():
        model.load_state_dict(torch.load(best_weights_path, weights_only=True))

    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(labels.numpy())

    cls_report = classification_report(all_targets, all_preds, target_names=CLASSES, output_dict=True)
    conf_mat = confusion_matrix(all_targets, all_preds).tolist()

    metrics_file = Path(results_dir) / "metrics" / "classification_metrics.json"
    result_data = {
        "best_val_acc": float(best_val_acc),
        "history": history,
        "classification_report": cls_report,
        "confusion_matrix": conf_mat,
        "classes": CLASSES,
    }
    with open(metrics_file, "w") as f:
        json.dump(result_data, f, indent=2)

    print(f"Classification training finished. Best Val Acc: {best_val_acc*100:.2f}%.")
    print(f"Metrics saved to {metrics_file}")
    return result_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_classifier(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

