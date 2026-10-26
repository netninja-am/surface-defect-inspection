"""
Dataset Preparation and Synthetic Defect Synthesis for Surface Defect Inspection.
Follows the NEU (Northeastern University) surface defect benchmark taxonomy:
6 defect classes: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches
plus normal (defect-free baseline).

Generates:
- Realistic synthetic surface defect images, bounding boxes, and segmentation masks.
- Automated train/val/test split manifests saved in data/splits.json.
- Step-by-step instructions for real NEU-DET / Severstal dataset downloads.
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
    "normal",
]

CLASS_TO_IDX = {cls_name: i for i, cls_name in enumerate(CLASSES)}
IDX_TO_CLASS = {i: cls_name for i, cls_name in enumerate(CLASSES)}


def create_base_metal_texture(
    width: int = 200, height: int = 200, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """
    Simulates a hot-rolled or cold-rolled metallic surface texture with
    directional rolling lines, subtle illumination gradients, and grain noise.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Base mean intensity (typical metallic gray 130-170)
    base_gray = rng.uniform(135, 165)
    img = np.full((height, width), base_gray, dtype=np.float32)

    # 1. Directional rolling lines (horizontal streaks)
    streak_profile = rng.normal(0.0, 4.0, size=(height, 1))
    streak_profile = np.repeat(streak_profile, width, axis=1)
    img += streak_profile

    # 2. Subtle illumination gradient across width or height
    grad_x = np.linspace(-10, 10, width)
    grad_y = np.linspace(-5, 5, height)[:, np.newaxis]
    img += grad_x + grad_y

    # 3. High-frequency metallic grain noise
    grain = rng.normal(0.0, 6.0, size=(height, width))
    img += grain

    return np.clip(img, 0, 255).astype(np.uint8)


def inject_crazing(
    img: np.ndarray, mask: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Crazing: network of fine, branching micro-cracks."""
    h, w = img.shape
    pil_img = Image.fromarray(img)
    pil_mask = Image.fromarray(mask)
    draw_img = ImageDraw.Draw(pil_img)
    draw_mask = ImageDraw.Draw(pil_mask)

    cx, cy = rng.integers(30, w - 30), rng.integers(30, h - 30)
    num_cracks = rng.integers(5, 12)
    coords_all = []

    for _ in range(num_cracks):
        curr_x, curr_y = cx + rng.integers(-20, 20), cy + rng.integers(-20, 20)
        curr_x = np.clip(curr_x, 10, w - 10)
        curr_y = np.clip(curr_y, 10, h - 10)
        steps = rng.integers(8, 20)
        for _ in range(steps):
            next_x = int(curr_x + rng.normal(0, 5))
            next_y = int(curr_y + rng.normal(0, 5))
            next_x = np.clip(next_x, 2, w - 3)
            next_y = np.clip(next_y, 2, h - 3)

            crack_val = int(rng.integers(30, 70))
            draw_img.line([(curr_x, curr_y), (next_x, next_y)], fill=crack_val, width=1)
            draw_mask.line([(curr_x, curr_y), (next_x, next_y)], fill=255, width=2)
            coords_all.extend([(curr_x, curr_y), (next_x, next_y)])
            curr_x, next_x = next_x, next_x
            curr_y = next_y

    all_x = [p[0] for p in coords_all]
    all_y = [p[1] for p in coords_all]
    bbox = [max(0, min(all_x) - 4), max(0, min(all_y) - 4), min(w, max(all_x) + 4), min(h, max(all_y) + 4)]
    return np.array(pil_img), np.array(pil_mask), bbox


def inject_inclusion(
    img: np.ndarray, mask: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Inclusion: dark embedded particulate oxide spots with blurred boundary."""
    h, w = img.shape
    pil_img = Image.fromarray(img)
    pil_mask = Image.fromarray(mask)
    draw_img = ImageDraw.Draw(pil_img)
    draw_mask = ImageDraw.Draw(pil_mask)

    cx, cy = rng.integers(35, w - 35), rng.integers(35, h - 35)
    rx, ry = rng.integers(8, 22), rng.integers(6, 18)
    bbox = [cx - rx, cy - ry, cx + rx, cy + ry]

    # Draw irregular dark shape
    draw_img.ellipse([bbox[0], bbox[1], bbox[2], bbox[3]], fill=int(rng.integers(25, 60)))
    draw_mask.ellipse([bbox[0], bbox[1], bbox[2], bbox[3]], fill=255)

    pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=1.2))
    return np.array(pil_img), np.array(pil_mask), bbox


def inject_patches(
    img: np.ndarray, mask: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Patches: localized region of irregular surface oxidation / brightness change."""
    h, w = img.shape
    pil_img = Image.fromarray(img)
    pil_mask = Image.fromarray(mask)
    draw_img = ImageDraw.Draw(pil_img)
    draw_mask = ImageDraw.Draw(pil_mask)

    cx, cy = rng.integers(40, w - 40), rng.integers(40, h - 40)
    w_box, h_box = rng.integers(25, 55), rng.integers(20, 50)
    bbox = [max(0, cx - w_box // 2), max(0, cy - h_box // 2), min(w, cx + w_box // 2), min(h, cy + h_box // 2)]

    patch_val = int(rng.choice([rng.integers(70, 100), rng.integers(190, 220)]))
    draw_img.rectangle(bbox, fill=patch_val)
    draw_mask.rectangle(bbox, fill=255)

    pil_img = pil_img.filter(ImageFilter.BoxBlur(radius=3))
    return np.array(pil_img), np.array(pil_mask), bbox


def inject_pitted_surface(
    img: np.ndarray, mask: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Pitted Surface: cluster of micro-pits with 3D shade."""
    h, w = img.shape
    pil_img = Image.fromarray(img)
    pil_mask = Image.fromarray(mask)
    draw_img = ImageDraw.Draw(pil_img)
    draw_mask = ImageDraw.Draw(pil_mask)

    cx, cy = rng.integers(40, w - 40), rng.integers(40, h - 40)
    radius_cluster = rng.integers(20, 45)
    num_pits = rng.integers(12, 35)

    pit_points = []
    for _ in range(num_pits):
        px = int(cx + rng.normal(0, radius_cluster * 0.45))
        py = int(cy + rng.normal(0, radius_cluster * 0.45))
        px = np.clip(px, 5, w - 6)
        py = np.clip(py, 5, h - 6)
        pr = rng.integers(1, 4)

        # Dark pit hole + bright highlight edge
        draw_img.ellipse([px - pr, py - pr, px + pr, py + pr], fill=int(rng.integers(20, 55)))
        draw_img.arc([px - pr, py - pr, px + pr, py + pr], start=45, end=135, fill=230, width=1)
        draw_mask.ellipse([px - pr, py - pr, px + pr, py + pr], fill=255)
        pit_points.extend([(px - pr, py - pr), (px + pr, py + pr)])

    min_x = max(0, min(p[0] for p in pit_points) - 2)
    min_y = max(0, min(p[1] for p in pit_points) - 2)
    max_x = min(w, max(p[0] for p in pit_points) + 2)
    max_y = min(h, max(p[1] for p in pit_points) + 2)
    return np.array(pil_img), np.array(pil_mask), [min_x, min_y, max_x, max_y]


def inject_rolled_in_scale(
    img: np.ndarray, mask: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Rolled-in scale: elongated dark scale pressing marks along rolling direction."""
    h, w = img.shape
    pil_img = Image.fromarray(img)
    pil_mask = Image.fromarray(mask)
    draw_img = ImageDraw.Draw(pil_img)
    draw_mask = ImageDraw.Draw(pil_mask)

    y_pos = rng.integers(30, h - 30)
    x_start = rng.integers(15, 40)
    x_len = rng.integers(80, 150)
    thickness = rng.integers(4, 12)

    bbox = [x_start, max(0, y_pos - thickness // 2), min(w, x_start + x_len), min(h, y_pos + thickness // 2)]
    scale_val = int(rng.integers(40, 75))

    draw_img.rectangle(bbox, fill=scale_val)
    draw_mask.rectangle(bbox, fill=255)
    pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=0.8))
    return np.array(pil_img), np.array(pil_mask), bbox


def inject_scratches(
    img: np.ndarray, mask: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Scratches: sharp directional linear gouge with adjacent highlight edge."""
    h, w = img.shape
    pil_img = Image.fromarray(img)
    pil_mask = Image.fromarray(mask)
    draw_img = ImageDraw.Draw(pil_img)
    draw_mask = ImageDraw.Draw(pil_mask)

    x1 = rng.integers(15, w // 2)
    y1 = rng.integers(15, h - 15)
    x2 = rng.integers(w // 2, w - 15)
    slope = rng.uniform(-0.8, 0.8)
    y2 = int(np.clip(y1 + (x2 - x1) * slope, 15, h - 15))

    # Dark furrow
    draw_img.line([(x1, y1), (x2, y2)], fill=int(rng.integers(15, 50)), width=2)
    # Bright ridge highlight right beside furrow
    draw_img.line([(x1, y1 + 1), (x2, y2 + 1)], fill=int(rng.integers(220, 255)), width=1)
    draw_mask.line([(x1, y1), (x2, y2)], fill=255, width=3)

    bbox = [min(x1, x2) - 2, min(y1, y2) - 2, max(x1, x2) + 2, max(y1, y2) + 2]
    return np.array(pil_img), np.array(pil_mask), bbox


def generate_synthetic_dataset(
    output_dir: str = "data/synthetic",
    samples_per_class: int = 50,
    img_size: Tuple[int, int] = (200, 200),
    seed: int = 42,
) -> Dict[str, object]:
    """
    Synthesizes the complete surface defect dataset with images, masks, and metadata.
    """
    rng = np.random.default_rng(seed)
    base_path = Path(output_dir)
    images_dir = base_path / "images"
    masks_dir = base_path / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    records = []
    injectors = {
        "crazing": inject_crazing,
        "inclusion": inject_inclusion,
        "patches": inject_patches,
        "pitted_surface": inject_pitted_surface,
        "rolled-in_scale": inject_rolled_in_scale,
        "scratches": inject_scratches,
    }

    item_id = 0
    w, h = img_size

    for cls_name in CLASSES:
        for s in range(samples_per_class):
            base_tex = create_base_metal_texture(w, h, rng=rng)
            mask = np.zeros((h, w), dtype=np.uint8)

            if cls_name == "normal":
                final_img = base_tex
                final_mask = mask
                bbox = [0, 0, 0, 0]
            else:
                injector = injectors[cls_name]
                final_img, final_mask, bbox = injector(base_tex, mask, rng)

            file_stem = f"{cls_name}_{s:04d}"
            img_file = images_dir / f"{file_stem}.png"
            mask_file = masks_dir / f"{file_stem}_mask.png"

            # Convert to RGB image
            rgb_img = np.stack([final_img, final_img, final_img], axis=-1)
            Image.fromarray(rgb_img).save(img_file)
            Image.fromarray(final_mask).save(mask_file)

            records.append({
                "id": int(item_id),
                "file_name": str(img_file.as_posix()),
                "mask_name": str(mask_file.as_posix()),
                "class_name": str(cls_name),
                "class_id": int(CLASS_TO_IDX[cls_name]),
                "bbox": [int(b) for b in bbox],
                "width": int(w),
                "height": int(h),
                "is_defect": int(cls_name != "normal"),
            })
            item_id += 1

    manifest_path = base_path / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(records, f, indent=2)

    return {"num_samples": len(records), "manifest_path": str(manifest_path), "records": records}


def create_stratified_splits(
    records: List[Dict],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    save_path: str = "data/splits.json",
) -> Dict[str, List[int]]:
    """
    Performs stratified partitioning ensuring uniform defect representation across splits.
    """
    rng = np.random.default_rng(seed)
    by_class: Dict[str, List[Dict]] = {c: [] for c in CLASSES}
    for r in records:
        by_class[r["class_name"]].append(r)

    splits: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}

    for cls_name, items in by_class.items():
        shuffled = list(rng.permutation(items))
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        splits["train"].extend(shuffled[:n_train])
        splits["val"].extend(shuffled[n_train:n_train + n_val])
        splits["test"].extend(shuffled[n_train + n_val:])

    # Shuffle each split
    for k in splits:
        splits[k] = list(rng.permutation(splits[k]))

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(splits, f, indent=2)

    summary = {k: len(splits[k]) for k in splits}
    print(f"Splits successfully saved to {save_path}: {summary}")
    return splits


def get_dataset_download_instructions() -> str:
    return """
================================================================================
REAL BENCHMARK DATASET DOWNLOAD INSTRUCTIONS (NEU Surface Defect Database)
================================================================================
To train or evaluate on the real Northeastern University (NEU) Surface Defect Database:

Option 1 (Official / Academic Mirror):
1. Download NEU-DET (hot-rolled steel strip surface defects, 1800 images):
   URL: http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm
2. Or via Kaggle:
   kaggle datasets download -d fantacher/neu-metal-surface-defects-data
3. Unzip the archive into data/raw/NEU-DET/
   Expected layout:
     data/raw/NEU-DET/
       ├── crazing/
       ├── inclusion/
       ├── patches/
       ├── pitted_surface/
       ├── rolled-in_scale/
       └── scratches/

Option 2 (Severstal Steel Defect Kaggle Challenge):
1. Download from: https://www.kaggle.com/c/severstal-steel-defect-detection
2. Place train_images/ and train.csv into data/raw/severstal/

Note: Large raw datasets are excluded from Git via .gitignore. Use data/prepare_data.py
to generate reproducible synthetic datasets for instant training, testing, and CI verification!
================================================================================
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset preparation and synthesis.")
    parser.add_argument("--samples-per-class", type=int, default=50, help="Samples per defect class.")
    parser.add_argument("--output-dir", type=str, default="data/synthetic", help="Output directory.")
    parser.add_argument("--instructions", action="store_true", help="Print real dataset instructions.")
    args = parser.parse_args()

    if args.instructions:
        print(get_dataset_download_instructions())
    else:
        print("Generating synthetic surface defect dataset...")
        result = generate_synthetic_dataset(output_dir=args.output_dir, samples_per_class=args.samples_per_class)
        print(f"Synthesized {result['num_samples']} total images across {len(CLASSES)} classes.")
        create_stratified_splits(result["records"], save_path="data/splits.json")
        print("\nPreparation complete. Run with --instructions to view real NEU download guide.")
