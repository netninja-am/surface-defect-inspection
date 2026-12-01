"""Normal-patch memory baseline using frozen ResNet-18 features."""

import hashlib
import json
import math
from datetime import datetime, timezone

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights


class PatchFeatureExtractor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.requires_grad_(False)

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, images):
        x = (images - self.mean) / self.std
        net = self.backbone
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        x = net.layer1(x)
        layer2 = net.layer2(x)
        layer3 = net.layer3(layer2)

        layer2 = F.avg_pool2d(layer2, 3, stride=1, padding=1)
        layer3 = F.avg_pool2d(layer3, 3, stride=1, padding=1)
        layer3 = F.interpolate(
            layer3,
            size=layer2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return torch.cat([layer2, layer3], dim=1)


@torch.inference_mode()
def score_patch_features(features, memory, query_chunk=512, bank_chunk=4096):
    """Return native-grid distance maps and maximum patch-distance scores."""
    batch, channels, height, width = features.shape
    if memory.ndim != 2 or memory.shape[1] != channels or not len(memory):
        raise ValueError("Invalid memory bank.")
    if not torch.isfinite(features).all() or not torch.isfinite(memory).all():
        raise ValueError("Non-finite features or memory.")

    queries = features.permute(0, 2, 3, 1).reshape(-1, channels)
    nearest = []

    for query in queries.split(query_chunk):
        minimum = torch.full(
            (len(query),), float("inf"), device=query.device
        )
        for bank in memory.split(bank_chunk):
            distances = torch.cdist(
                query, bank, p=2,
                compute_mode="use_mm_for_euclid_dist",
            )
            minimum = torch.minimum(minimum, distances.min(dim=1).values)
        nearest.append(minimum)

    maps = torch.cat(nearest).reshape(batch, height, width)
    if not torch.isfinite(maps).all():
        raise RuntimeError("Non-finite anomaly distances.")
    scores = maps.flatten(1).max(dim=1).values
    return maps, scores


def fit_mvtec_patch_memory(category="carpet"):
    from config import OUTPUT_DIR
    from datasets.mvtec_ad import (
        build_mvtec_normal_loader, MVTEC_MANIFEST,
    )
    from engine.train import set_seed

    seed = 42
    image_size = 256
    patches_per_image = 64
    batch_size = 8

    set_seed(seed)
    # Save these settings so reload uses the same numerical policy.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest_bytes = MVTEC_MANIFEST.read_bytes()
    train_loader = build_mvtec_normal_loader(
        category=category, split="train",
        batch_size=batch_size, image_size=image_size,
    )
    val_loader = build_mvtec_normal_loader(
        category=category, split="val",
        batch_size=batch_size, image_size=image_size,
    )

    for field in ("image_id", "image_sha256"):
        train_ids = {r[field] for r in train_loader.dataset.records}
        val_ids = {r[field] for r in val_loader.dataset.records}
        if train_ids & val_ids:
            raise ValueError(f"Train/validation overlap: {field}")

    extractor = PatchFeatureExtractor(pretrained=True).to(device).eval()
    bank_parts = []
    provenance = []

    print(f"Category: {category} | Device: {device}", flush=True)

    with torch.inference_mode():
        for step, batch in enumerate(train_loader, 1):
            features = extractor(batch["image"].to(device))
            patches = features.permute(0, 2, 3, 1).flatten(1, 2)

            for image_id, image_patches in zip(batch["image_id"], patches):
                # Sampling is stable even if loader ordering changes.
                digest = hashlib.sha256(
                    f"{seed}:{image_id}".encode("utf-8")
                ).digest()
                image_seed = int.from_bytes(digest[:8], "little") % (2**63 - 1)
                generator = torch.Generator().manual_seed(image_seed)
                indices = torch.randperm(
                    len(image_patches), generator=generator
                )[:patches_per_image]

                bank_parts.append(
                    image_patches[indices.to(device)].cpu()
                )
                provenance.append({
                    "image_id": image_id,
                    "patch_indices": indices.tolist(),
                })

            if step % 5 == 0 or step == len(train_loader):
                print(f"  Feature batches: {step}/{len(train_loader)}", flush=True)

    memory = torch.cat(bank_parts).contiguous().to(device)
    if not torch.isfinite(memory).all():
        raise RuntimeError("Non-finite memory bank.")

    records = []
    with torch.inference_mode():
        for step, batch in enumerate(val_loader, 1):
            features = extractor(batch["image"].to(device))
            _, scores = score_patch_features(features, memory)

            for image_id, score in zip(batch["image_id"], scores.cpu().tolist()):
                records.append({"image_id": image_id, "score": score})

            print(f"  Calibration batches: {step}/{len(val_loader)}", flush=True)

    values = np.array([r["score"] for r in records], dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise RuntimeError("Invalid calibration scores.")

    threshold = float(np.quantile(values, 0.95, method="higher"))
    flagged = int((values > threshold).sum())

    settings = {
        "dataset": "MVTec AD",
        "category": category,
        "model": "ResNet18PatchMemory",
        "implementation": "random-sampled patch memory; not full PatchCore",
        "seed": seed,
        "image_size": image_size,
        "batch_size": batch_size,
        "weights": "ResNet18_Weights.IMAGENET1K_V1",
        "layers": ["layer2", "layer3"],
        "feature_dimension": int(memory.shape[1]),
        "feature_grid": [int(features.shape[2]), int(features.shape[3])],
        "local_pooling": "3x3 average, stride 1, padding 1",
        "alignment": "bilinear layer3 to layer2; align_corners=False",
        "preprocessing": "RGB /255; INTER_AREA 256x256; ImageNet normalization",
        "patches_per_training_image": patches_per_image,
        "distance": "Euclidean nearest training-bank feature",
        "image_score": "maximum native-grid patch distance",
        "threshold_quantile": 0.95,
        "quantile_method": "higher",
        "decision_rule": "score > image_threshold",
        "tf32": False,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "training_images": len(train_loader.dataset),
        "normal_validation_images": len(records),
        "torch_version": str(torch.__version__),
    }

    run_dir = OUTPUT_DIR / "checkpoints" / (
        f"mvtec_{category}_patch_memory_"
        f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    torch.save({
        "settings": settings,
        "extractor_state_dict": {
            key: value.detach().cpu()
            for key, value in extractor.state_dict().items()
        },
        "memory_bank": memory.cpu(),
        "image_threshold": threshold,
        "calibration_scores": records,
        "bank_provenance": provenance,
    }, run_dir / "model.pt")

    report = {
        "settings": settings,
        "memory_bank_shape": list(memory.shape),
        "image_threshold": threshold,
        "normal_validation_flagged": flagged,
        "normal_validation_flagged_fraction": flagged / len(records),
        "calibration_scores": records,
        "test_evaluated": False,
        "pixel_threshold_calibrated": False,
        "note": "Normal-validation calibration is not an independent performance estimate.",
    }
    (run_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )

    print(f"\nMemory bank: {list(memory.shape)}")
    print(f"Image threshold: {threshold:.8f}")
    print(f"Normal validation flagged: {flagged}/{len(records)}")
    print(f"Results saved: {run_dir}")
    print("No test images or anomaly masks were loaded.")
    return run_dir