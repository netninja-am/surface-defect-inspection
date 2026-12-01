"""Shared project paths, dataset settings, training parameters and camera settings.

Implementation pending.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

NEU_ROOT = PROJECT_ROOT / "data" / "raw" / "neu_det"
NEU_IMAGES = NEU_ROOT / "IMAGES"
NEU_ANNOTATIONS = NEU_ROOT / "ANNOTATIONS"

NEU_CLASSES = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)

CLASS_TO_ID = {
    name: index for index, name in enumerate(NEU_CLASSES)
}

OUTPUT_DIR = PROJECT_ROOT / "outputs"

SPLIT_MANIFEST = (
    PROJECT_ROOT / "data" / "splits" / "neu_det" / "manifest.json"
)

IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 0
SEED = 42

EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 5

# Initial decision threshold; tune later using validation data only.
PREDICTION_THRESHOLD = 0.5

CLASSIFIER_CHECKPOINT = (
    OUTPUT_DIR
    / "checkpoints"
    / "neu_resnet18_20261029_170802_756109"
    / "best_model.pt"
)

SEGMENTATION_CHECKPOINT = (
    OUTPUT_DIR
    / "checkpoints"
    / "kolektor_unet_20261101_111701_287108"
    / "best_model.pt"
)

SEVERSTAL_CHECKPOINT = (
    OUTPUT_DIR
    / "checkpoints"
    / "severstal_resnet18_20261104_223101_369518"
    / "best_model.pt"
)

GC10_CHECKPOINT = (
    OUTPUT_DIR
    / "checkpoints"
    / "gc10_fasterrcnn_mobilenet_20261105_081557_178505"
    / "best_model.pt"
)