# Model Cards: Surface Defect AI Architectures

---

## Model Card 1: DefectClassifier (ResNet-Style CNN + Grad-CAM)
- **Model Type:** Deep Convolutional Neural Network with Residual Blocks.
- **Input:** $3 \times 200 \times 200$ RGB surface image patch.
- **Output:** Probability distribution over 7 defect classes.
- **Parameters:** ~1.2M trainable parameters.
- **Objective:** Cross-Entropy Loss with AdamW optimizer ($\text{lr}=10^{-3}$, weight decay $=10^{-4}$) and Cosine Annealing learning rate schedule.
- **Explainability:** Built-in Grad-CAM module hooks activations and gradients from `stage3` to output normalized $200 \times 200$ attention heatmaps.
- **Intended Use:** High-throughput automated classification of incoming surface patches.

---

## Model Card 2: DefectUNet (Pixel-Level Segmentation)
- **Model Type:** Encoder-Decoder U-Net with Skip Connections.
- **Input:** $3 \times 200 \times 200$ RGB surface image patch.
- **Output:** $1 \times 200 \times 200$ pixel-level defect probability mask.
- **Loss Function:** Hybrid loss: $0.4 \times \text{BCEWithLogitsLoss} + 0.6 \times \text{DiceLoss}$.
- **Evaluation Metrics:** Mean Intersection-over-Union (mIoU) and Dice Coefficient (F1 Score).
- **Intended Use:** Precision measurement of defect area percentage and morphological boundary profiling.

---

## Model Card 3: DefectDetector (Single-Stage Grid Detector)
- **Model Type:** Grid-based Single-Stage Feature Pyramid Detector.
- **Grid Resolution:** $12 \times 12$ spatial anchors.
- **Output per Cell:** Objectness confidence (1), class logits (7), normalized bounding box $[c_x, c_y, w, h]$ (4).
- **Post-Processing:** Non-Maximum Suppression (NMS) with configurable IoU threshold (default 0.5).
- **Intended Use:** Localization and spatial extent bounding for robotic spot-grinders and laser marking.

---

## Model Card 4: DefectVAE (Variational Autoencoder)
- **Model Type:** Convolutional Variational Autoencoder.
- **Latent Dimension:** 64 continuous latent variables.
- **Objective:** $\mathcal{L}_{\text{VAE}} = \text{MSE}(x, \hat{x}) + \beta \cdot D_{\text{KL}}(q(z|x) \parallel p(z))$.
- **Inference Capability:**
  1. **Unsupervised Anomaly Detection:** Pixel-wise reconstruction residual map $|x - \hat{x}|$ highlights out-of-distribution defects without mask training labels.
  2. **Generative Sampling:** Latent vector decoding generates diverse synthetic metal textures.

---

## Model Card 5: InspectionReportTransformer (Transformer Encoder)
- **Model Type:** Multi-Head Self-Attention Transformer Encoder.
- **Architecture:** 2 encoder layers, 4 attention heads, $d_{\text{model}}=64$, $d_{\text{ff}}=128$, sinusoidal positional encodings.
- **Multi-task Heads:**
  1. **Defect Severity:** Negligible (0), Minor (1), Major (2), Critical (3).
  2. **Quality Action:** Pass (0), Re-Inspect (1), Rework (2), Scrap (3).
- **Intended Use:** Parsing NDT technician logs, ultrasonic comments, and shift operator reports into automated ERP/MES quality decisions.

