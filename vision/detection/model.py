"""
Single-Stage Surface Defect Bounding Box Detector.
Features backbone feature extractor, classification head, and box regression head
with Non-Maximum Suppression (NMS) and IoU evaluation.
"""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Computes pairwise IoU between two sets of bounding boxes [x1, y1, x2, y2].
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2 - inter
    return inter / (union + 1e-7)


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.5) -> torch.Tensor:
    """
    Non-Maximum Suppression (NMS) in PyTorch.
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    order = scores.argsort(descending=True)

    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        xx1 = torch.max(x1[i], x1[order[1:]])
        yy1 = torch.max(y1[i], y1[order[1:]])
        xx2 = torch.min(x2[i], x2[order[1:]])
        yy2 = torch.min(y2[i], y2[order[1:]])

        w = (xx2 - xx1).clamp(min=0)
        h = (yy2 - yy1).clamp(min=0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-7)

        ids = (ovr <= iou_threshold).nonzero().squeeze(1)
        order = order[ids + 1]

    return torch.tensor(keep, dtype=torch.int64, device=boxes.device)


class DefectDetector(nn.Module):
    """
    Direct grid-based single-stage defect detector.
    Backbone: Conv stages downsampling by 16x (e.g. 200x200 -> 12x12 feature map).
    Each grid cell predicts:
      - objectness / defect confidence (1)
      - defect class logits (num_classes)
      - normalized bounding box coordinates [cx, cy, w, h] (4)
    """

    def __init__(self, num_classes: int = 7, grid_size: int = 12):
        super().__init__()
        self.num_classes = num_classes
        self.grid_size = grid_size

        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.AdaptiveAvgPool2d((grid_size, grid_size)),
        )

        # Heads
        # Out channels per cell = 1 (conf) + num_classes (class logits) + 4 (box coords)
        out_channels = 1 + num_classes + 4
        self.head = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, out_channels, kernel_size=1),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        raw_pred = self.head(features)  # (B, out_channels, S, S)
        B, C, S, _ = raw_pred.shape

        # Permute to (B, S, S, C)
        raw_pred = raw_pred.permute(0, 2, 3, 1)

        conf = torch.sigmoid(raw_pred[..., 0])  # (B, S, S)
        cls_logits = raw_pred[..., 1 : 1 + self.num_classes]  # (B, S, S, num_classes)
        boxes = torch.sigmoid(raw_pred[..., 1 + self.num_classes :])  # (B, S, S, 4)

        return conf, cls_logits, boxes


class DetectionLoss(nn.Module):
    """Multi-task loss for Defect Detection: Objectness BCE + Class CE + Box Smooth L1."""

    def __init__(self, lambda_box: float = 5.0, lambda_conf: float = 1.0, lambda_cls: float = 1.0):
        super().__init__()
        self.lambda_box = lambda_box
        self.lambda_conf = lambda_conf
        self.lambda_cls = lambda_cls
        self.bce = nn.BCELoss()
        self.ce = nn.CrossEntropyLoss()
        self.smooth_l1 = nn.SmoothL1Loss()

    def forward(
        self,
        conf_pred: torch.Tensor,
        cls_pred: torch.Tensor,
        box_pred: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        img_size: Tuple[int, int] = (200, 200),
    ) -> torch.Tensor:
        device = conf_pred.device
        B, S, _ = conf_pred.shape
        conf_target = torch.zeros_like(conf_pred)
        w_img, h_img = img_size

        box_loss = torch.tensor(0.0, device=device)
        cls_loss = torch.tensor(0.0, device=device)
        matched_cells = 0

        for b in range(B):
            tgt_boxes = targets[b]["boxes"]
            tgt_labels = targets[b]["labels"]

            if tgt_boxes.numel() > 0:
                # Use primary defect box
                box = tgt_boxes[0]
                cx = ((box[0] + box[2]) / 2.0) / w_img
                cy = ((box[1] + box[3]) / 2.0) / h_img
                bw = ((box[2] - box[0])) / w_img
                bh = ((box[3] - box[1])) / h_img

                grid_x = int(torch.clamp(cx * S, 0, S - 1).item())
                grid_y = int(torch.clamp(cy * S, 0, S - 1).item())

                conf_target[b, grid_y, grid_x] = 1.0

                pred_box = box_pred[b, grid_y, grid_x]
                target_box = torch.tensor([cx, cy, bw, bh], device=device)
                box_loss = box_loss + self.smooth_l1(pred_box, target_box)

                pred_cls = cls_pred[b, grid_y, grid_x].unsqueeze(0)
                cls_loss = cls_loss + self.ce(pred_cls, tgt_labels[0:1].to(device))
                matched_cells += 1

        conf_loss = self.bce(conf_pred, conf_target)
        if matched_cells > 0:
            box_loss = box_loss / matched_cells
            cls_loss = cls_loss / matched_cells

        total_loss = self.lambda_conf * conf_loss + self.lambda_box * box_loss + self.lambda_cls * cls_loss
        return total_loss

