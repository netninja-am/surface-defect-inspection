"""
Unit tests for Vision classification, segmentation, and detection models.
"""

import pytest
import torch
import numpy as np

from vision.classification.model import DefectClassifier, GradCAM
from vision.segmentation.model import DefectUNet, DiceLoss, CombinedBCEDiceLoss, compute_segmentation_metrics
from vision.detection.model import DefectDetector, box_iou, nms


def test_defect_classifier_forward():
    model = DefectClassifier(num_classes=7, in_channels=3)
    x = torch.randn(2, 3, 200, 200)
    out = model(x)
    assert out.shape == (2, 7)


def test_gradcam_generation():
    model = DefectClassifier(num_classes=7, in_channels=3)
    cam = GradCAM(model)
    x = torch.randn(1, 3, 200, 200)
    heatmap, pred_class = cam.generate_heatmap(x)

    assert heatmap.shape == (200, 200)
    assert 0 <= pred_class < 7
    assert 0.0 <= heatmap.min()
    assert heatmap.max() <= 1.0


def test_defect_unet_forward():
    model = DefectUNet(in_channels=3, out_channels=1)
    x = torch.randn(2, 3, 128, 128)
    out = model(x)
    assert out.shape == (2, 1, 128, 128)


def test_dice_loss_and_metrics():
    criterion = DiceLoss()
    logits = torch.tensor([[[[10.0, -10.0], [-10.0, 10.0]]]])  # sigmoid -> near 1, 0, 0, 1
    targets = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    loss = criterion(logits, targets)
    assert loss.item() < 0.1  # Very low loss for near-perfect match

    metrics = compute_segmentation_metrics(logits, targets)
    assert metrics["iou"] > 0.9
    assert metrics["dice"] > 0.9


def test_detection_iou_and_nms():
    boxes1 = torch.tensor([[10.0, 10.0, 50.0, 50.0]])
    boxes2 = torch.tensor([[10.0, 10.0, 50.0, 50.0], [60.0, 60.0, 100.0, 100.0]])
    iou = box_iou(boxes1, boxes2)
    assert iou.shape == (1, 2)
    assert torch.isclose(iou[0, 0], torch.tensor(1.0), atol=1e-3)
    assert torch.isclose(iou[0, 1], torch.tensor(0.0), atol=1e-3)

    # NMS
    boxes = torch.tensor([
        [10.0, 10.0, 50.0, 50.0],
        [11.0, 11.0, 51.0, 51.0],  # Heavy overlap
        [100.0, 100.0, 140.0, 140.0],  # Disjoint
    ])
    scores = torch.tensor([0.9, 0.8, 0.7])
    keep = nms(boxes, scores, iou_threshold=0.5)
    assert len(keep) == 2
    assert keep[0].item() == 0
    assert keep[1].item() == 2


def test_defect_detector_forward():
    model = DefectDetector(num_classes=7, grid_size=12)
    x = torch.randn(2, 3, 200, 200)
    conf, cls_logits, boxes = model(x)

    assert conf.shape == (2, 12, 12)
    assert cls_logits.shape == (2, 12, 12, 7)
    assert boxes.shape == (2, 12, 12, 4)

