"""Small YOLO and RetinaNet construction and common prediction adapters.

Implementation pending.
"""

"""Object detection models for surface inspection."""

import torch
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


GC10_CLASSES = (
    "punching_hole",
    "welding_line",
    "crescent_gap",
    "water_spot",
    "oil_spot",
    "silk_spot",
    "inclusion",
    "rolled_pit",
    "crease",
    "waist_folding",
)


def build_gc10_detector(pretrained=True):
    """Build a detector with labels 1–10; label 0 is background."""

    weights = (
        FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        if pretrained else None
    )

    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=weights,
        weights_backbone=None,
        min_size=640,
        max_size=1333,
        box_detections_per_img=100,
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        num_classes=len(GC10_CLASSES) + 1,
    )

    return model


def check_gc10_detector():
    """Check losses, backward propagation and prediction structure.

    Uses a synthetic image: this is an interface check, not a dataset
    check or an accuracy measurement. No optimizer update is performed.
    """

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = build_gc10_detector(pretrained=True).to(device)

    # RGB float image in [0, 1].
    # The detector handles its own resizing and normalization.
    height, width = 640, 1280
    image = torch.rand(3, height, width, device=device)

    target = {
        "boxes": torch.tensor(
            [
                [120.0, 100.0, 300.0, 350.0],
                [650.0, 200.0, 1050.0, 500.0],
            ],
            dtype=torch.float32,
            device=device,
        ),
        "labels": torch.tensor(
            [1, 10],
            dtype=torch.int64,
            device=device,
        ),
    }

    print(f"Device: {device}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Input shape: {tuple(image.shape)}")
    print("Output classes: 11 (background + 10 defects)")

    model.train()
    model.zero_grad(set_to_none=True)

    losses = model([image], [target])
    expected_losses = {
        "loss_classifier",
        "loss_box_reg",
        "loss_objectness",
        "loss_rpn_box_reg",
    }

    if set(losses) != expected_losses:
        raise RuntimeError(f"Unexpected loss keys: {list(losses)}")

    for name, value in losses.items():
        if not torch.isfinite(value).all():
            raise RuntimeError(f"Non-finite loss: {name}")
        print(f"{name}: {value.item():.6f}")

    total_loss = sum(losses.values())
    total_loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]

    if not gradients:
        raise RuntimeError("No gradients were produced.")

    if not all(torch.isfinite(gradient).all().item()
               for gradient in gradients):
        raise RuntimeError("Non-finite gradients detected.")

    head_gradient = (
        model.roi_heads.box_predictor.cls_score.weight.grad
    )
    if head_gradient is None or head_gradient.abs().sum().item() == 0:
        raise RuntimeError("Detection head received no nonzero gradient.")

    print("Backward-pass checks passed.")
    model.zero_grad(set_to_none=True)

    model.eval()
    with torch.inference_mode():
        prediction = model([image])[0]

    boxes = prediction["boxes"]
    labels = prediction["labels"]
    scores = prediction["scores"]

    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise RuntimeError("Invalid box shape.")

    if labels.shape != (len(boxes),) or scores.shape != (len(boxes),):
        raise RuntimeError("Prediction lengths differ.")

    if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
        raise RuntimeError("Non-finite predictions.")

    if len(boxes):
        valid_boxes = (
            (boxes[:, 0] >= 0)
            & (boxes[:, 1] >= 0)
            & (boxes[:, 2] <= width)
            & (boxes[:, 3] <= height)
            & (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1])
        )
        if not valid_boxes.all():
            raise RuntimeError("Invalid box coordinates.")

        if not ((labels >= 1) & (labels <= 10)).all():
            raise RuntimeError("Predicted label outside 1–10.")

        if not ((scores >= 0) & (scores <= 1)).all():
            raise RuntimeError("Invalid scores.")

    print(f"Prediction boxes shape: {tuple(boxes.shape)}")
    print(f"Prediction labels shape: {tuple(labels.shape)}")
    print(f"Prediction scores shape: {tuple(scores.shape)}")
    print("\nGC10 detector model checks passed.")
    print("Synthetic input only; predictions have no defect meaning.")
    print("No optimizer update or validation/test evaluation performed.")

def build_neu_retinanet(pretrained=True):
    """RetinaNet ResNet50 FPN v2; NEU labels 1..6, unused slot 0."""
    import math
    from torchvision.models.detection import (
        retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights,
    )
    from config import NEU_CLASSES

    model = retinanet_resnet50_fpn_v2(
        weights=RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None,
        weights_backbone=None,
        min_size=320, max_size=320,
        score_thresh=0.05, nms_thresh=0.5, detections_per_img=100,
    )
    head = model.head.classification_head
    classes = len(NEU_CLASSES) + 1
    head.num_classes = classes
    head.cls_logits = torch.nn.Conv2d(
        model.backbone.out_channels, head.num_anchors * classes,
        kernel_size=3, stride=1, padding=1,
    )
    torch.nn.init.normal_(head.cls_logits.weight, std=0.01)
    torch.nn.init.constant_(head.cls_logits.bias, -math.log(99.0))
    # Keep the trainable parameter policy identical when rebuilding for reload.
    for name, parameter in model.backbone.body.named_parameters():
        parameter.requires_grad_(name.startswith(("layer2.", "layer3.", "layer4.")))
    return model


def check_neu_retinanet():
    """One real training batch; no optimizer update or checkpoint write."""
    from datasets.neu_det import build_neu_detection_loader
    from config import SEED

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    loader = build_neu_detection_loader("train", batch_size=2)
    images, targets = next(iter(loader))
    images = [image.to(device) for image in images]
    targets = [{key: value.to(device) for key, value in target.items()}
               for target in targets]
    model = build_neu_retinanet(pretrained=True).to(device)
    model.train()
    # Freeze BatchNorm running statistics for this small-batch baseline.
    # Apply this again after model.train() in the later training loop.
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    print("Device:", device, flush=True)
    print("Model: RetinaNet ResNet50 FPN v2")
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print("Input shapes:", [list(image.shape) for image in images])
    print("Internal resize: 320 x 320 for square images")
    print("Defect IDs: 1-6; slot 0 reserved and excluded from defect results")
    model.zero_grad(set_to_none=True)
    losses = model(images, targets)
    if set(losses) != {"classification", "bbox_regression"}:
        raise RuntimeError(f"Unexpected losses: {list(losses)}")
    for name, loss in losses.items():
        if not torch.isfinite(loss).all():
            raise RuntimeError(f"Non-finite loss: {name}")
        print(f"{name}: {loss.item():.6f}")
    total = sum(losses.values())
    total.backward()
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    missing = [name for name, p in parameters if p.grad is None]
    if missing:
        raise RuntimeError(f"Missing gradients: {missing}")
    if not all(torch.isfinite(p.grad).all() for _, p in parameters):
        raise RuntimeError("Non-finite gradient")
    if model.head.classification_head.cls_logits.weight.grad.abs().sum().item() == 0:
        raise RuntimeError("Classification output received no nonzero gradient")
    print("All trainable parameters received finite gradients.")
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode():
        predictions = model(images)
    if len(predictions) != len(images):
        raise RuntimeError("Prediction batch size mismatch")
    for image, prediction in zip(images, predictions):
        boxes, labels, scores = (prediction[k] for k in ("boxes", "labels", "scores"))
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise RuntimeError("Invalid output box shape")
        if labels.shape != (len(boxes),) or scores.shape != (len(boxes),):
            raise RuntimeError("Output lengths differ")
        if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
            raise RuntimeError("Non-finite prediction")
        if not ((labels >= 0) & (labels <= 6)).all():
            raise RuntimeError("Invalid predicted class")
        height, width = image.shape[-2:]
        if not (
            (boxes[:, :2] >= 0).all()
            and (boxes[:, 2] <= width).all()
            and (boxes[:, 3] <= height).all()
            and (boxes[:, 2:] > boxes[:, :2]).all()
            and ((scores >= 0) & (scores <= 1)).all()
        ):
            raise RuntimeError("Invalid output coordinates/scores")
        print("Defect prediction boxes:", list(boxes[labels > 0].shape))
    if device.type == "cuda":
        print(f"Peak allocated GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print("NEU RetinaNet forward/backward check: PASS")
    print("Untrained NEU head: predictions are not accuracy results.")
    print("No optimizer step taken or checkpoint saved.")
    print("Validation and test images were not loaded.")
