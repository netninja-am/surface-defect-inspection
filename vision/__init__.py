"""
Vision Package: Surface Defect Classification, Segmentation, and Detection.
"""

from vision.classification.model import DefectClassifier, GradCAM
from vision.segmentation.model import DefectUNet, DiceLoss, CombinedBCEDiceLoss, compute_segmentation_metrics
from vision.detection.model import DefectDetector, DetectionLoss, nms, box_iou

__all__ = [
    "DefectClassifier",
    "GradCAM",
    "DefectUNet",
    "DiceLoss",
    "CombinedBCEDiceLoss",
    "compute_segmentation_metrics",
    "DefectDetector",
    "DetectionLoss",
    "nms",
    "box_iou",
]

