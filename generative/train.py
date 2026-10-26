"""
Training pipeline for Variational Autoencoder (VAE) Anomaly Detection.
"""

import sys
import json
import argparse
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from data.dataset import get_dataloaders
from generative.model import DefectVAE, VAELoss


def train_vae(
    epochs: int = 15,
    batch_size: int = 16,
    latent_dim: int = 64,
    beta: float = 0.5,
    lr: float = 1e-3,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    save_dir: str = "weights",
    results_dir: str = "results",
) -> Dict[str, object]:
    print(f"--> Initializing Defect VAE training on {device}...")
    loaders = get_dataloaders(task="classification", batch_size=batch_size)
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    model = DefectVAE(in_channels=3, latent_dim=latent_dim, img_size=200).to(device)
    criterion = VAELoss(beta=beta)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "recon_loss": [], "kl_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_weights_path = Path(save_dir) / "vae_best.pt"
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    (Path(results_dir) / "metrics").mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_total = 0.0
        running_recon = 0.0
        running_kl = 0.0
        batches = 0

        for images, _ in train_loader:
            images = images.to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(images)
            loss, recon_l, kl_l = criterion(recon, images, mu, logvar)
            loss.backward()
            optimizer.step()

            running_total += loss.item()
            running_recon += recon_l.item()
            running_kl += kl_l.item()
            batches += 1

        scheduler.step()
        train_loss = running_total / max(1, batches)
        recon_loss = running_recon / max(1, batches)
        kl_loss = running_kl / max(1, batches)

        # Validation
        model.eval()
        val_total = 0.0
        val_batches = 0
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(device)
                recon, mu, logvar = model(images)
                loss, _, _ = criterion(recon, images, mu, logvar)
                val_total += loss.item()
                val_batches += 1

        val_loss = val_total / max(1, val_batches)
        history["train_loss"].append(train_loss)
        history["recon_loss"].append(recon_loss)
        history["kl_loss"].append(kl_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {train_loss:.4f} (Recon: {recon_loss:.4f}, KL: {kl_loss:.4f}) | "
            f"Val Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_weights_path)

    torch.save(model.state_dict(), Path(save_dir) / "vae_final.pt")

    metrics_file = Path(results_dir) / "metrics" / "vae_metrics.json"
    result_data = {
        "best_val_loss": float(best_val_loss),
        "latent_dim": latent_dim,
        "beta": beta,
        "history": history,
    }
    with open(metrics_file, "w") as f:
        json.dump(result_data, f, indent=2)

    print(f"VAE training finished. Best Val Loss: {best_val_loss:.4f}.")
    return result_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--latent-dim", type=int, default=64)
    args = parser.parse_args()

    train_vae(epochs=args.epochs, batch_size=args.batch_size, latent_dim=args.latent_dim)

