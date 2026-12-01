"""Image/box/mask previews, overlays, loss curves and comparison plots.

Implementation pending.
"""
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from config import NEU_CLASSES, OUTPUT_DIR
from datasets.neu_det import NEUDataset


def show_samples():
    dataset = NEUDataset()
    selected = {}

    # Read every sample to check image/XML consistency and box bounds.
    for index in range(len(dataset)):
        sample = dataset[index]

        for label in set(sample["labels"]):
            if label not in selected:
                selected[label] = sample

    print(f"Validated image/annotation pairs: {len(dataset)}")
    print(f"Defect categories found: {len(selected)}")

    figure, axes = plt.subplots(2, 3, figsize=(12, 8))

    for axis, category in zip(axes.flat, NEU_CLASSES):
        axis.axis("off")

        if category not in selected:
            axis.set_title(f"{category}: no sample found")
            continue

        sample = selected[category]
        rgb_image = cv2.cvtColor(sample["image"], cv2.COLOR_BGR2RGB)

        axis.imshow(rgb_image)

        for box, label in zip(sample["boxes"], sample["labels"]):
            xmin, ymin, xmax, ymax = box

            rectangle = Rectangle(
                (xmin, ymin),
                xmax - xmin,
                ymax - ymin,
                linewidth=1.5,
                edgecolor="lime",
                facecolor="none",
            )

            axis.add_patch(rectangle)
            axis.text(
                xmin,
                max(0, ymin - 3),
                label,
                color="yellow",
                fontsize=7,
                backgroundcolor="black",
            )

        axis.set_title(sample["image_id"], fontsize=10)

    figure.suptitle("NEU-DET: annotation inspection", fontsize=15)
    figure.tight_layout()

    save_path = OUTPUT_DIR / "predictions" / "neu_annotation_preview.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=160, bbox_inches="tight")

    print(f"Preview saved: {save_path}")
    plt.show()


if __name__ == "__main__":
    show_samples()