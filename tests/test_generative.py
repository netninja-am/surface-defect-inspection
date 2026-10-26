"""
Unit tests for Generative Variational Autoencoder (VAE) and Anomaly Detection.
"""

import pytest
import torch
from generative.model import DefectVAE, VAELoss


def test_vae_shapes_and_reparameterization():
    vae = DefectVAE(in_channels=3, latent_dim=32, img_size=200)
    x = torch.randn(2, 3, 200, 200)

    recon, mu, logvar = vae(x)
    assert recon.shape == (2, 3, 200, 200)
    assert mu.shape == (2, 32)
    assert logvar.shape == (2, 32)

    # Sigmoid output bounded in [0, 1]
    assert recon.min() >= 0.0
    assert recon.max() <= 1.0


def test_vae_loss():
    criterion = VAELoss(beta=1.0)
    x = torch.rand(2, 3, 200, 200)
    recon = torch.rand(2, 3, 200, 200)
    mu = torch.zeros(2, 32)
    logvar = torch.zeros(2, 32)  # exp(0) = 1, std = 1

    total_loss, recon_l, kl_l = criterion(recon, x, mu, logvar)
    assert total_loss.item() > 0.0
    # For mu=0, logvar=0, KL divergence must be exactly 0
    assert torch.isclose(kl_l, torch.tensor(0.0), atol=1e-5)


def test_vae_anomaly_map():
    vae = DefectVAE(in_channels=3, latent_dim=32, img_size=200)
    x = torch.randn(1, 3, 200, 200)
    anomaly_map, score = vae.compute_anomaly_map(x)

    assert anomaly_map.shape == (1, 1, 200, 200)
    assert isinstance(score, float)
    assert score >= 0.0

