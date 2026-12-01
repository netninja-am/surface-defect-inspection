# Surface Defect Inspection Platform

A Python and Streamlit application for inspecting industrial surface images. It supports defect classification, bounding-box detection, pixel-level segmentation, and anomaly localization. The interface accepts images, camera captures, live camera feeds, and recorded video. It also provides inspection history and PDF report export.

## Inspection profiles

| Dataset | Inspection tasks | Models |
| --- | --- | --- |
| NEU-DET | Defect classification and detection | ResNet-18, RetinaNet |
| KolektorSDD2 | Defect segmentation | U-Net |
| Severstal | Defect classification and segmentation | ResNet-18, U-Net |
| GC10-DET | Defect detection | Faster R-CNN with a MobileNet backbone |
| MVTec AD (tile and carpet) | Anomaly localization | Patch memory |

## Setup

Use Python 3.10 or later. Run these commands from the project root in PowerShell.

```powershell
git clone https://github.com/netninja-am/surface-defect-inspection.git
cd surface-defect-inspection
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision numpy opencv-python matplotlib scikit-learn streamlit torchmetrics pycocotools Pillow reportlab PyYAML
.venv\Scripts\python.exe -m utils.check_environment
```

The environment check reports installed package versions and accelerator availability. Install a compatible PyTorch and torchvision build for your machine if you plan to train with CUDA.

## Train and run a first inspection

1. Obtain NEU-DET and place its images in `data/raw/neu_det/IMAGES/` and its XML annotations in `data/raw/neu_det/ANNOTATIONS/`.
2. Create the split manifest, then train the default NEU-DET classifier. Training uses pretrained ResNet-18 weights, which torchvision may download on the first run.

   ```powershell
   .venv\Scripts\python.exe -m datasets.prepare
   .venv\Scripts\python.exe -m engine.train
   ```

3. Find the new `best_model.pt` under `outputs/checkpoints/neu_resnet18_*/`. Set `CLASSIFIER_CHECKPOINT` in [config.py](config.py) to that file. Replace the example path below with the same file to evaluate the classifier on the validation split.

   ```powershell
   .venv\Scripts\python.exe -m engine.evaluate --checkpoint "outputs/checkpoints/<run-folder>/best_model.pt"
   ```

4. Start the app, select **NEU-DET** and its classification profile, then upload a surface image.

   ```powershell
   .venv\Scripts\python.exe -m streamlit run main.py
   ```

Each profile requires a compatible trained checkpoint. If one is missing, the app displays the expected path. Profile paths are defined in [config.py](config.py) and [app/interface.py](app/interface.py).

## Repository layout

| Path | Purpose |
| --- | --- |
| `main.py`, `app/` | Streamlit entry point and inspection interface |
| `config.py`, `datasets/` | Project settings, dataset loaders, audits, and splits |
| `models/`, `engine/` | Model definitions, training, evaluation, and inference |
| `inspection/`, `guidance/` | Image and video inspection, quality checks, and profile-specific guidance |
| `reporting/` | Inspection history and PDF reports |
| `experiments/`, `utils/` | Experiments and environment diagnostics |

The Git repository contains the source code and its history. Raw and processed datasets, split manifests, trained weights, and generated outputs are local artifacts excluded by [`.gitignore`](.gitignore).
