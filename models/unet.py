"""U-Net segmentation with dataset-specific output heads.

Implementation pending.
"""

"""Small U-Net for binary surface-defect segmentation."""

import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False,
            ),
            nn.GroupNorm(4, out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False,
            ),
            nn.GroupNorm(4, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs):
        return self.layers(inputs)


class SmallUNet(nn.Module):
    def __init__(self,out_channels=1):
        super().__init__()

        self.pool = nn.MaxPool2d(2)

        self.encoder1 = DoubleConv(3, 16)
        self.encoder2 = DoubleConv(16, 32)
        self.encoder3 = DoubleConv(32, 64)

        self.bottleneck = DoubleConv(64, 128)

        self.decoder3 = DoubleConv(128 + 64, 64)
        self.decoder2 = DoubleConv(64 + 32, 32)
        self.decoder1 = DoubleConv(32 + 16, 16)

        self.output = nn.Conv2d(16, out_channels, kernel_size=1)
    @staticmethod
    def upsample_to(inputs, reference):
        return F.interpolate(
            inputs,
            size=reference.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def forward(self, inputs):
        skip1 = self.encoder1(inputs)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))

        features = self.bottleneck(self.pool(skip3))

        features = self.upsample_to(features, skip3)
        features = self.decoder3(
            torch.cat([features, skip3], dim=1)
        )

        features = self.upsample_to(features, skip2)
        features = self.decoder2(
            torch.cat([features, skip2], dim=1)
        )

        features = self.upsample_to(features, skip1)
        features = self.decoder1(
            torch.cat([features, skip1], dim=1)
        )

        # Raw logits: sigmoid is applied only when interpreting output.
        return self.output(features)


def check_model():
    from datasets.kolektor_sdd2 import build_segmentation_loader

    torch.manual_seed(42)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    loader = build_segmentation_loader(
        split="train",
        augment=False,
    )
    images, masks = next(iter(loader))

    images = images.to(device)
    masks = masks.to(device)

    model = SmallUNet().to(device)
    model.eval()

    with torch.inference_mode():
        logits = model(images)
        loss = nn.BCEWithLogitsLoss()(logits, masks)
        scores = torch.sigmoid(logits)

    assert logits.shape == masks.shape
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)
    assert ((scores >= 0) & (scores <= 1)).all()

    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print(f"Device: {device}")
    print(f"Parameters: {parameter_count:,}")
    print(f"Input shape: {images.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"Target shape: {masks.shape}")
    print(f"Initial BCE loss: {loss.item():.6f}")
    print(
        "Untrained pixel-score range: "
        f"{scores.min().item():.4f} to {scores.max().item():.4f}"
    )
    print("\nU-Net forward-pass checks passed.")
    print("No training or test evaluation was performed.")


if __name__ == "__main__":
    check_model()