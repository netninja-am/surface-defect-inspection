# Surface Defect Inspection Platform (SEM-5 Capstone Project)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![NumPy](https://img.shields.io/badge/NumPy-First--Principles-013243.svg)](https://numpy.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20UI-FF4B4B.svg)](https://streamlit.io/)
[![Pytest](https://img.shields.io/badge/pytest-22%2F22%20passing-brightgreen.svg)](https://docs.pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end, multi-paradigm Machine Learning and Deep Learning system for industrial metallic surface quality assurance. Combines pure NumPy first-principles implementations (with numerical gradient checking), deep computer vision pipelines (classification, segmentation, detection), generative modeling (unsupervised VAE anomaly detection), and transformer natural language processing for non-destructive testing (NDT) report analysis.

---

## Repository Structure

```
surface_defect_project/
├── data/               # Dataset preparation, synthetic texture engine, and saved splits
├── fundamentals/       # NumPy neurons, MLP, backpropagation, and learning rules from scratch
├── vision/             # Computer vision: Classification (Grad-CAM), detection, segmentation (U-Net)
├── generative/         # Convolutional VAE experiment for unsupervised anomaly detection
├── language/           # Transformer report encoder for defect severity & quality action
├── app/                # Streamlit interactive diagnostic studio and live inspection interface
├── configs/            # YAML training configurations for all paradigms
├── tests/              # Unit and mathematical gradient check test suite (22 tests)
├── results/            # Benchmark metrics JSON, training curves, confusion matrix, failure cases
├── weights/            # Model checkpoint storage (large binary weights excluded from Git)
├── docs/               # Comprehensive project report, dataset card, model cards, progress log
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation and quickstart instructions
```

---

## Key Features & Theoretical Foundations

### 1. NumPy Fundamentals from First Principles
- **Neuron & Layer Implementations:** Dense linear layers with He and Xavier/Glorot normal/uniform initializations, Inverted Dropout.
- **Activation Functions & Analytical Derivatives:** Exact vector Jacobian derivations for `Sigmoid`, `ReLU`, `LeakyReLU`, `Tanh`, and `Softmax`.
- **First-Order Optimizers:** Custom implementations of vanilla `SGD`, `SGDMomentum`, `RMSprop`, and `Adam` with bias corrections.
- **Rigorous Gradient Verification:** Two-sided numerical finite-difference checker achieving relative error $< 5.29 \times 10^{-9}$ (tolerance $10^{-5}$):
  $$\left( \frac{\partial L}{\partial \theta} \right)_{\text{num}} = \frac{L(\theta + \epsilon) - L(\theta - \epsilon)}{2\epsilon}$$

### 2. Multi-Paradigm Computer Vision
- **Multi-Class Classification:** Deep residual CNN categorizing NEU surface defects (`crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`, `normal`).
- **Grad-CAM Explainability:** Gradient-weighted Class Activation Mapping overlaying visual heatmaps to verify focus on actual defect morphology.
- **Pixel-Level Segmentation:** U-Net encoder-decoder with skip connections and dynamic spatial interpolation trained with a hybrid **Dice Loss + BCE Loss** ($92.56\%$ test Dice, $86.47\%$ test IoU).
- **Object Detection:** Single-stage grid detector outputting bounding boxes with Non-Maximum Suppression (NMS) and IoU evaluation.

### 3. Generative Modeling (Variational Autoencoder)
- Convolutional VAE utilizing the reparameterization trick ($z = \mu + \sigma \odot \epsilon$).
- **Unsupervised Anomaly Detection:** Trained on normal surfaces; defect localization achieved via pixel-wise reconstruction residual maps:
  $$\text{Residual}(x, y) = |x(x, y) - \hat{x}(x, y)|$$
- **Generative Synthesis:** Decodes arbitrary latent vectors $z \sim \mathcal{N}(0, I)$ to synthesize diverse metallic textures.

### 4. Language & Quality Assurance NLP
- Custom Transformer Encoder tokenizing and analyzing NDT logs and inspector comments.
- Simultaneously predicts **Defect Severity** (`Negligible`, `Minor`, `Major`, `Critical`) and **Quality Action** (`Pass`, `Re-Inspect`, `Rework`, `Scrap`).

### 5. Interactive Streamlit Studio
- 5-tab application for live diagnostic inspection, upload custom surfaces, adjust mask thresholds, explore the latent space, and train interactive 2D decision boundaries.

---

## Dataset Preparation Instructions

Per repository guidelines, large datasets are kept out of version control via `.gitignore`. You can either synthesize a reproducible dataset instantly or download the real NEU-DET benchmark.

### Option 1: Instant Synthetic Dataset Generation (Recommended)
Generate 245 realistic surface defect images and masks with stratified splits:
```bash
python -m data.prepare_data --samples-per-class 35
```
This procedurally creates images in `data/synthetic/` and saves deterministic train/val/test splits in `data/splits.json`.

### Option 2: Real Benchmark Download (NEU Surface Defect Database)
1. Download NEU-DET (1800 images, 6 defect classes):
   ```bash
   kaggle datasets download -d fantacher/neu-metal-surface-defects-data -p data/raw/
   unzip data/raw/neu-metal-surface-defects-data.zip -d data/raw/NEU-DET/
   ```
2. Or view instructions directly from the CLI:
   ```bash
   python -m data.prepare_data --instructions
   ```

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/surface_defect_project.git
   cd surface_defect_project
   ```

2. **Create and activate virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Quickstart Commands

### 1. Run NumPy Fundamentals & Gradient Checking Demo
```bash
python -m fundamentals.demo
```
*Verifies analytical gradients against numerical finite differences ($10^{-9}$ error) and compares optimizer convergence (SGD vs Momentum vs RMSprop vs Adam).*

### 2. Run Complete Training & Benchmark Pipeline
```bash
python -m results.generate_benchmarks
```
*Trains all vision, generative, and language models on GPU/CPU, outputs evaluation curves in `results/plots/`, JSON metrics in `results/metrics/`, failure analyses in `results/failure_cases/`, and checkpoints in `weights/`.*

### 3. Launch Interactive Streamlit Studio
```bash
streamlit run app/main.py
```
*Opens the web dashboard in your browser (`http://localhost:8501`).*

### 4. Run the Automated Test Suite
```bash
pytest tests -v
```
*Executes all 22 unit, integration, and gradient checking tests.*

---

## Benchmark Results

| Model Paradigm | Metric | Score / Result |
|:---|:---|:---:|
| **Fundamentals (NumPy MLP)** | Gradient Check Max Relative Error | **$5.29 \times 10^{-9}$** (Tolerance $10^{-5}$) |
| **Defect Classifier (ResNet+GradCAM)** | Validation Accuracy | **$85.71\%$** |
| **Defect Segmenter (U-Net)** | Test Dice Score (F1) / Test IoU | **$92.56\%$** / **$86.47\%$** |
| **Defect Detector** | Validation Loss | **$0.5091$** |
| **Generative VAE** | Anomaly Residual Detection | Converged ($0.78$ loss) |
| **Report Transformer** | Multi-task Severity & Action | Trained with Attention Masking |

Evaluation plots and confusion matrices are located in `results/plots/`.

---

## Academic Documentation

Full academic capstone documentation is available in the `docs/` folder:
- [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md): Comprehensive academic report covering theoretical formulation, architecture design, and comparative analysis.
- [docs/DATASET_CARD.md](docs/DATASET_CARD.md): Detailed dataset documentation, procedural synthesis physics, and split statistics.
- [docs/MODEL_CARDS.md](docs/MODEL_CARDS.md): Formal model cards for all 5 implemented architectures.
- [docs/PROGRESS.md](docs/PROGRESS.md): Milestone checklist and UPES Sem-5 capstone evaluation log.

---

## Git Workflow & Repository Hygiene
- Git initialized from the beginning.
- Large binary datasets (`data/raw/`, `data/synthetic/`) and heavy model weights (`weights/*.pt`) are excluded from Git commits via `.gitignore`.
- Deterministic splits (`data/splits.json`), lightweight vocabulary (`weights/vocab.json`), and metrics summaries (`results/metrics/`) are tracked for full reproducibility.

