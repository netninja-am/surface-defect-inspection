# Dataset Card: Surface Defect Inspection Benchmarks

## 1. Overview
This dataset card provides full documentation for both the benchmark **NEU (Northeastern University) Surface Defect Database** and the reproducible **Synthetic Defect Synthesis Engine** provided within this repository.

---

## 2. Benchmark Dataset: NEU Surface Defect Database (NEU-DET)
- **Origin:** Northeastern University (NEU), School of Metallurgy and Materials Engineering.
- **Modality:** High-resolution grayscale industrial imaging of hot-rolled steel strips.
- **Total Images:** 1,800 images (300 samples per class).
- **Resolution:** 200 $\times$ 200 pixels.
- **Defect Taxonomy:**
  1. `crazing`: High-density network of branching micro-cracks formed by thermal fatigue.
  2. `inclusion`: Non-metallic oxide and slag particles trapped inside the steel matrix.
  3. `patches`: Large plate-like oxidized regions from roll friction and uneven cooling.
  4. `pitted_surface`: Clustered micro-cavities caused by corrosion or descaling failure.
  5. `rolled-in_scale`: Elongated oxide scales pressed directly into the steel sheet.
  6. `scratches`: Linear abrasive furrows with paired highlight edges.
  7. `normal`: Defect-free nominal surface baseline.

### Real Dataset Download Instructions
Large binary datasets are kept out of the repository per project guidelines. To download the real dataset:
```bash
# Option A: Kaggle CLI
kaggle datasets download -d fantacher/neu-metal-surface-defects-data -p data/raw/
unzip data/raw/neu-metal-surface-defects-data.zip -d data/raw/NEU-DET/

# Option B: Run prepare_data with instructions flag
python -m data.prepare_data --instructions
```

---

## 3. Synthetic Defect Synthesis Engine
To enable 100% immediate reproducibility without requiring multi-gigabyte external downloads, `data/prepare_data.py` implements a physics-inspired parametric procedural generator:
- **Base Metal Substrate:** Directional rolling grain streaks, Gaussian micro-texture, and subtle continuous illumination gradients.
- **Crazing Injector:** Random-walk branching micro-crack vectors with randomized intensity profiles.
- **Inclusion Injector:** Irregular dark particle ellipses with Gaussian edge diffusion.
- **Patches Injector:** Regional surface oxidation blocks with low/high contrast variation and boundary blurring.
- **Pitted Surface Injector:** Clustered micro-pits with 3D directional light/shadow relief.
- **Rolled-in Scale Injector:** Longitudinal rolling indentations along horizontal rolling axes.
- **Scratches Injector:** Paired furrow lines (dark trough + bright ridge) with randomized trajectory angles.

---

## 4. Stratified Data Splits
Partitions are saved deterministically in `data/splits.json`:
- **Train Split (70%):** Model parameter optimization.
- **Validation Split (15%):** Hyperparameter tuning, learning rate scheduling, and early stopping.
- **Test Split (15%):** Out-of-sample final evaluation and confusion matrix computation.

All splits maintain identical class balance with strict sample isolation to prevent data leakage.

