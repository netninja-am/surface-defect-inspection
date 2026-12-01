"""Inspection profiles and their supported model scope."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProductProfile:
    profile_id: str
    display_name: str
    material: str
    component: str
    dataset: str
    task: str
    model_key: str
    supported_defects: tuple[str, ...]
    scope_note: str


STEEL_SURFACE = ProductProfile(
    profile_id="steel_surface_neu",
    display_name="NEU-DET — Classification",
    material="Steel",
    component="Surface",
    dataset="NEU-DET",
    task="Multi-label image classification",
    model_key="neu_resnet18",
    supported_defects=(
        "crazing",
        "inclusion",
        "patches",
        "pitted_surface",
        "rolled-in_scale",
        "scratches",
    ),
    scope_note=(
        "Trained on NEU-DET steel-surface images. "
        "Performance on other materials or camera conditions "
        "has not been established."
    ),
)

KOLEKTOR_SURFACE = ProductProfile(
    profile_id="kolektor_surface",
    display_name="KolektorSDD2 — Segmentation",
    material="Dataset-specific industrial surface",
    component="Surface",
    dataset="KolektorSDD2",
    task="Binary defect segmentation",
    model_key="kolektor_unet",
    supported_defects=("surface_defect",),
    scope_note=(
        "Experimental segmentation trained on KolektorSDD2. "
        "Highlights predicted regions without identifying defect types. "
        "Other products and camera conditions have not been validated."
    ),
)

SEVERSTAL_SURFACE = ProductProfile(
    profile_id="steel_surface_severstal",
    display_name="Severstal — Classification",
    material="Steel",
    component="Surface",
    dataset="Severstal",
    task="Multi-label image classification",
    model_key="severstal_resnet18",
    supported_defects=(
        "class_1",
        "class_2",
        "class_3",
        "class_4",
    ),
    scope_note=(
        "Experimental classification trained on Severstal steel images. "
        "Predicts four dataset-defined defect classes. "
        "Other products and camera conditions have not been validated."
    ),
)

GC10_SURFACE = ProductProfile(
    profile_id="steel_surface_gc10",
    display_name="GC10-DET — Detection",
    material="Steel",
    component="Surface",
    dataset="GC10-DET",
    task="Object detection",
    model_key="gc10_fasterrcnn_mobilenet",
    supported_defects=(
        "punching_hole", "welding_line", "crescent_gap", "water_spot",
        "oil_spot", "silk_spot", "inclusion", "rolled_pit", "crease",
        "waist_folding",
    ),
    scope_note=(
        "Experimental detection trained on GC10-DET. "
        "Displays predicted defect classes and bounding boxes. "
        "Other products and camera conditions have not been validated."
    ),
)

MVTEC_CARPET = ProductProfile(
    profile_id="mvtec_carpet", display_name="MVTec AD — Carpet",
    material="Carpet", component="Surface", dataset="MVTec AD — carpet",
    task="Image anomaly detection with relative heatmap",
    model_key="mvtec_carpet_patch_memory", supported_defects=("anomaly",),
    scope_note=("Experimental carpet-only model. Flags unusual appearance without identifying defect types. "
                "Heatmaps are not validated defect masks. Other materials and camera conditions are unvalidated."),
)

MVTEC_TILE = ProductProfile(
    profile_id="mvtec_tile", display_name="MVTec AD — Tile",
    material="Tile", component="Surface", dataset="MVTec AD — tile",
    task="Image anomaly detection with relative heatmap",
    model_key="mvtec_tile_patch_memory", supported_defects=("anomaly",),
    scope_note=("Experimental tile-only model. Flags unusual appearance without identifying defect types. "
                "Heatmaps are not validated defect masks. Gray-stroke and rough defects were sometimes missed in testing. "
                "Other materials and camera conditions are unvalidated."),
)

SEVERSTAL_SEGMENTATION = ProductProfile(
    profile_id="steel_surface_severstal_segmentation",
    display_name="Severstal — Segmentation",
    material="Steel", component="Surface", dataset="Severstal",
    task="Four-class pixel segmentation",
    model_key="severstal_unet",
    supported_defects=("class_1", "class_2", "class_3", "class_4"),
    scope_note=(
        "Experimental pixel segmentation for 1600 × 256 steel images. "
        "Class numbers follow dataset annotations. Predicted regions can be "
        "missed or incorrect; image coverage is not physical damage severity."
    ),
)

NEU_DETECTION = ProductProfile(
    profile_id="steel_surface_neu_detection",
    display_name="NEU-DET — Detection",
    material="Steel", component="Surface", dataset="NEU-DET",
    task="Object detection", model_key="neu_retinanet",
    supported_defects=STEEL_SURFACE.supported_defects,
    scope_note=(
        "Experimental NEU-DET bounding-box detection. "
        "Display threshold 0.50 is provisional, not calibrated for acceptance. "
        "Other materials and camera conditions have not been validated."
    ),
)

PRODUCT_PROFILES = {
    NEU_DETECTION.profile_id: NEU_DETECTION,
    SEVERSTAL_SEGMENTATION.profile_id: SEVERSTAL_SEGMENTATION,
    MVTEC_TILE.profile_id: MVTEC_TILE,
    MVTEC_CARPET.profile_id: MVTEC_CARPET,
    GC10_SURFACE.profile_id: GC10_SURFACE,
    STEEL_SURFACE.profile_id: STEEL_SURFACE,
    KOLEKTOR_SURFACE.profile_id: KOLEKTOR_SURFACE,
    SEVERSTAL_SURFACE.profile_id: SEVERSTAL_SURFACE,
}


def get_product_profile(profile_id: str) -> ProductProfile:
    try:
        return PRODUCT_PROFILES[profile_id]
    except KeyError as error:
        raise ValueError(
            f"Unsupported product profile: {profile_id}"
        ) from error