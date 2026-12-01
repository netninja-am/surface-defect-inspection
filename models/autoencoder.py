"""Normal-only reconstruction anomaly baseline.

Implementation pending.
"""
"""Convolutional autoencoder for normal-only MVTec reconstruction."""

import torch
from torch import nn


class MVTecAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 128, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, images):
        return self.decoder(self.encoder(images))


def check_mvtec_autoencoder(category="carpet"):
    from datasets.mvtec_ad import build_mvtec_normal_loader

    torch.manual_seed(42)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    loader = build_mvtec_normal_loader(
        category=category,
        split="train",
        batch_size=8,
        image_size=256,
    )
    images = next(iter(loader))["image"].to(device)

    model = MVTecAutoencoder().to(device)
    model.train()
    reconstructed = model(images)

    assert reconstructed.shape == images.shape
    assert torch.isfinite(reconstructed).all()
    assert ((reconstructed >= 0) & (reconstructed <= 1)).all()

    loss = nn.MSELoss()(reconstructed, images)
    assert torch.isfinite(loss)
    loss.backward()

    gradient_sum = 0.0
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f"Missing gradient: {name}"
        assert torch.isfinite(parameter.grad).all(), name
        gradient_sum += parameter.grad.abs().sum().item()

    assert gradient_sum > 0, "All gradients are zero."

    print(f"Category: {category}")
    print(f"Device: {device}")
    print(f"Training images: {len(loader.dataset)}")
    print(f"Input shape: {images.shape}")
    print(f"Reconstruction shape: {reconstructed.shape}")
    print(f"Initial MSE: {loss.item():.6f}")
    print("Autoencoder forward/backward check: PASS")
    print("No optimizer step taken or checkpoint saved.")
    print("Validation and test images were not loaded.")


if __name__ == "__main__":
    check_mvtec_autoencoder()