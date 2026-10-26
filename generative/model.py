"""
Convolutional Variational Autoencoder (VAE) for Surface Defect Modeling and Anomaly Detection.
Supports:
- Reparameterization trick for end-to-end gradient backpropagation.
- Reconstruction loss (MSE/BCE) + analytical KL divergence with beta annealing.
- Unsupervised anomaly map generation and scoring via reconstruction residual.
"""

from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class DefectVAE(nn.Module):
    """
    Convolutional VAE architecture.
    Encoder maps (B, 3, H, W) -> latent mean (mu) and log-variance (logvar).
    Decoder reconstructs image (B, 3, H, W) from sampled latent vector z.
    """

    def __init__(self, in_channels: int = 3, latent_dim: int = 64, img_size: int = 200):
        super().__init__()
        self.latent_dim = latent_dim
        self.in_channels = in_channels
        self.img_size = img_size

        # Encoder: 200x200 -> 100x100 -> 50x50 -> 25x25
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d((12, 12)),
        )

        self.flatten_dim = 256 * 12 * 12
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)

        # Decoder
        self.decoder_input = nn.Linear(latent_dim, self.flatten_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # 24x24
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 48x48
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 96x96
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(32, in_channels, kernel_size=4, stride=2, padding=1),  # 192x192
            nn.Upsample(size=(img_size, img_size), mode="bilinear", align_corners=False),
            nn.Sigmoid(),  # Pixel values in [0, 1]
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(x)
        features = torch.flatten(features, 1)
        mu = self.fc_mu(features)
        logvar = self.fc_logvar(features)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        z = mu + sigma * epsilon where epsilon ~ N(0, I)
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        feat = self.decoder_input(z)
        feat = feat.view(-1, 256, 12, 12)
        return self.decoder(feat)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)
        return reconstruction, mu, logvar

    def compute_anomaly_map(self, x: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """
        Computes pixel-wise reconstruction residual |x - x_recon| and global anomaly score.
        """
        self.eval()
        with torch.no_grad():
            x_norm = (x - x.min()) / (x.max() - x.min() + 1e-8)
            recon, _, _ = self.forward(x_norm)
            diff = torch.abs(x_norm - recon)
            anomaly_map = torch.mean(diff, dim=1, keepdim=True)
            score = float(torch.mean(anomaly_map).item())
        return anomaly_map, score


class VAELoss(nn.Module):
    """
    Combined reconstruction loss (MSE) and Kullback-Leibler (KL) Divergence:
        Loss = ReconLoss + beta * KL
    """

    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = beta

    def forward(
        self, recon_x: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Scale input into [0, 1] for matching sigmoid output
        x_target = (x - x.amin(dim=(2, 3), keepdim=True)) / (
            x.amax(dim=(2, 3), keepdim=True) - x.amin(dim=(2, 3), keepdim=True) + 1e-8
        )
        recon_loss = F.mse_loss(recon_x, x_target, reduction="mean")

        # KL divergence = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())

        total_loss = recon_loss + self.beta * kl_loss
        return total_loss, recon_loss, kl_loss

