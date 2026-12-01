"""ResNet-18 classification with separate dataset-specific output heads.

Implementation pending.
"""
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

from config import NEU_CLASSES, SEED


class DefectClassifier(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            ResNet18_Weights.IMAGENET1K_V1
            if pretrained
            else None
        )

        self.network = resnet18(weights=weights)

        # Replace the original ImageNet classification layer.
        input_features = self.network.fc.in_features

        self.network.fc = nn.Linear(
            input_features,
            len(NEU_CLASSES),
        )

    def forward(self, images):
        # Return raw scores (logits), not sigmoid probabilities.
        return self.network(images)


def check_model():
    from datasets.neu_det import build_loader

    torch.manual_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    loader = build_loader("train")
    images, targets = next(iter(loader))

    images = images.to(device)
    targets = targets.to(device)

    model = DefectClassifier(pretrained=True).to(device)
    model.eval()

    loss_function = nn.BCEWithLogitsLoss()

    # Forward-pass check only: no parameter updates.
    with torch.no_grad():
        logits = model(images)
        loss = loss_function(logits, targets)
        probabilities = torch.sigmoid(logits)

    assert logits.shape == targets.shape
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)

    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("Input shape:", images.shape)
    print("Output shape:", logits.shape)
    print("Target shape:", targets.shape)
    print(f"Parameters: {parameter_count:,}")
    print(f"Initial batch loss: {loss.item():.4f}")

    print("\nFirst image — untrained defect-head scores:")

    for label, probability in zip(
        NEU_CLASSES,
        probabilities[0].cpu().tolist(),
    ):
        print(f"  {label}: {probability:.4f}")

    print("\nModel forward-pass checks passed.")

class SeverstalClassifier(torch.nn.Module):
    """Predict four independent Severstal defect labels."""

    def __init__(self, pretrained=True):
        super().__init__()

        from torchvision.models import resnet18, ResNet18_Weights

        weights = (
            ResNet18_Weights.IMAGENET1K_V1
            if pretrained else None
        )

        self.network = resnet18(weights=weights)
        input_features = self.network.fc.in_features
        self.network.fc = torch.nn.Linear(input_features, 4)

    def forward(self, images):
        # Raw logits: BCEWithLogitsLoss applies sigmoid internally.
        return self.network(images)


def check_severstal_classifier():
    from datasets.severstal import (
        build_severstal_classification_loader,
    )

    torch.manual_seed(42)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    loader = build_severstal_classification_loader(
        split="train",
        batch_size=8,
        augment=False,
    )
    batch = next(iter(loader))
    images = batch["image"].to(device)
    targets = batch["target"].to(device)

    model = SeverstalClassifier(pretrained=True).to(device)
    model.eval()

    with torch.no_grad():
        logits = model(images)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets
        )
        scores = torch.sigmoid(logits)

    assert logits.shape == targets.shape == (8, 4)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)
    assert torch.all((scores >= 0) & (scores <= 1))

    print(f"Device: {device}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Input shape: {images.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"Target shape: {targets.shape}")
    print(f"Initial BCE loss: {loss.item():.6f}")

    print("\nFirst image — untrained defect-head scores:")
    for class_id, score in enumerate(scores[0].tolist(), start=1):
        print(f"  Class {class_id}: {score:.4f}")

    print("\nSeverstal classifier forward-pass checks passed.")
    print("No training or validation/test evaluation was performed.")

if __name__ == "__main__":
    check_model()