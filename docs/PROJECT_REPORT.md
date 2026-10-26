# Academic Capstone Project Report: Multi-Paradigm Surface Defect Inspection System

**Course:** B.Tech / Semester 5 Project  
**Institution:** University of Petroleum and Energy Studies (UPES)  
**Domain:** Artificial Intelligence, Computer Vision & Industrial Quality Assurance  
**Repository:** `surface_defect_project`  

---

## 1. Abstract
Automated visual inspection of metallic surfaces is a mission-critical component of modern continuous hot-rolling and cold-rolling manufacturing lines. Undetected micro-defects—such as crazing, metallurgical slag inclusions, surface patches, pitted cavities, rolled-in scale, and deep scratches—can propagate under mechanical stress, leading to catastrophic structural failure in automotive, aerospace, and energy infrastructure. 

This project develops an end-to-end, multi-paradigm quality assurance framework. The framework is grounded in:
1. **Mathematical first-principles implementation** of neural networks, backpropagation, and first-order optimization algorithms (SGD, SGDMomentum, RMSprop, Adam) implemented strictly in pure NumPy, rigorously validated with two-sided numerical gradient checking to within $10^{-8}$ relative error.
2. **Deep Computer Vision pipelines** encompassing multi-class defect classification with Gradient-Weighted Class Activation Mapping (Grad-CAM), pixel-level defect segmentation via U-Net optimized with hybrid Binary Cross-Entropy and Dice loss, and single-stage bounding-box defect localization.
3. **Generative Modeling** leveraging a Convolutional Variational Autoencoder (VAE) for unsupervised defect anomaly localization via reconstruction residual maps $|x - \hat{x}|$ without requiring dense annotation masks.
4. **Natural Language Processing** via a custom Transformer Encoder that tokenizes and parses industrial non-destructive testing (NDT) logs and operator comments to predict defect severity levels and automated quality disposition actions (Pass, Re-Inspect, Rework, Scrap).
5. **Interactive Diagnostic Studio** built on Streamlit providing real-time model inference, Grad-CAM visualization, latent space synthesis, and live decision boundary training.

---

## 2. Problem Statement & Industrial Motivation
In high-speed metallurgical processing (strip speeds exceeding 15–30 m/s), manual inspection is physically impossible, highly subjective, and prone to fatigue. Standard computer vision benchmarks, notably the Northeastern University (NEU) Surface Defect Database, categorize six primary surface defect typologies:
- **Crazing:** Micro-fissures formed during cooling and cyclic thermal fatigue.
- **Inclusion:** Non-metallic particulate oxides or slag entrapped during solidification.
- **Patches:** Regional oxide skin variations caused by non-uniform contact with guide rolls.
- **Pitted Surface:** Cavities caused by periodic descaling failure or chemical corrosion.
- **Rolled-in Scale:** Mill scale pressed directly into the steel surface during hot rolling.
- **Scratches:** Directional furrows caused by guide friction, characterized by paired dark troughs and bright edge burrs.

To address these defects comprehensively, an automated QA platform must not only categorize defective sheets, but localize their precise boundary contours, detect bounding extents, flag out-of-distribution textures via unsupervised anomaly detection, and interpret inspector notes into actionable ERP/MES disposition commands.

---

## 3. Theoretical Foundations: NumPy Implementation from First Principles
To establish foundational theoretical rigor, the `fundamentals` package implements neural architectures without relying on automatic differentiation libraries (such as PyTorch or TensorFlow).

### 3.1 Neuron & Forward Propagation
For an input vector $X \in \mathbb{R}^{N \times D_{\text{in}}}$, weights $W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$, and bias $b \in \mathbb{R}^{1 \times D_{\text{out}}}$:
$$Z = X W + b$$

### 3.2 Analytical Backpropagation via Vector Jacobians
Given upstream gradient $\frac{\partial L}{\partial Z} = \Delta \in \mathbb{R}^{N \times D_{\text{out}}}$:
$$\frac{\partial L}{\partial W} = X^T \Delta, \quad \frac{\partial L}{\partial b} = \sum_{i=1}^N \Delta_i, \quad \frac{\partial L}{\partial X} = \Delta W^T$$

### 3.3 Activation Functions & Exact Derivatives
- **Sigmoid:** $\sigma(z) = \frac{1}{1 + e^{-z}}, \quad \sigma'(z) = \sigma(z)(1 - \sigma(z))$
- **ReLU:** $\text{ReLU}(z) = \max(0, z), \quad \text{ReLU}'(z) = \mathbf{1}(z > 0)$
- **LeakyReLU:** $\text{LeakyReLU}(z) = z \text{ if } z > 0 \text{ else } \alpha z$
- **Softmax:** $S_i = \frac{e^{z_i - \max(z)}}{\sum_j e^{z_j - \max(z)}}, \quad \frac{\partial L}{\partial z_i} = S_i \left( \frac{\partial L}{\partial S_i} - \sum_k \frac{\partial L}{\partial S_k} S_k \right)$

### 3.4 First-Order Optimizers
- **SGD with Momentum:** $v_t = \beta v_{t-1} + (1 - \beta) g_t, \quad \theta_t = \theta_{t-1} - \eta v_t$
- **RMSprop:** $s_t = \gamma s_{t-1} + (1 - \gamma) g_t^2, \quad \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{s_t + \epsilon}} g_t$
- **Adam:** $\hat{m}_t = \frac{\beta_1 m_{t-1} + (1-\beta_1)g_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{\beta_2 v_{t-1} + (1-\beta_2)g_t^2}{1 - \beta_2^t}, \quad \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$

### 3.5 Numerical Gradient Checking
To guarantee backpropagation correctness, finite differences are computed:
$$\left( \frac{\partial L}{\partial \theta_j} \right)_{\text{num}} = \frac{L(\theta_j + \epsilon) - L(\theta_j - \epsilon)}{2\epsilon}$$
$$\text{Relative Error} = \frac{\|\nabla_{\text{analytical}} - \nabla_{\text{numerical}}\|_2}{\|\nabla_{\text{analytical}}\|_2 + \|\nabla_{\text{numerical}}\|_2 + 10^{-15}} < 10^{-8}$$
Empirical tests confirmed exact gradient concordance across all layers.

---

## 4. Computer Vision Architecture
The vision module provides three distinct complementary inspection modes:

### 4.1 Classification with Explainability (Grad-CAM)
- **Backbone:** Deep convolutional network with residual connections, batch normalization, and global average pooling.
- **Grad-CAM:** Computes gradient of predicted class score $y^c$ with respect to activation feature maps $A^k$ of the final conv stage:
  $$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{i, j}^k}, \quad L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)$$
  This highlights the precise defect locus, confirming model reliance on true defect features rather than background illumination artifacts.

### 4.2 Pixel-Level Segmentation (U-Net)
- **Architecture:** Symmetric 4-level contraction and expansion paths with skip connections preserving spatial resolution.
- **Objective:** Combined BCE + Dice Loss mitigating extreme defect foreground sparsity:
  $$\mathcal{L}_{\text{hybrid}} = 0.4 \cdot \mathcal{L}_{\text{BCE}} + 0.6 \cdot \left(1 - \frac{2 |P \cap T| + 1}{|P| + |T| + 1}\right)$$

### 4.3 Defect Detection (Single-Stage Grid Detector)
- Predicts defect objectness, class distribution, and normalized bounding box coordinates $[c_x, c_y, w, h]$ per grid cell with Non-Maximum Suppression (NMS).

---

## 5. Generative Modeling: VAE Anomaly Detection
In industrial environments, collecting labeled examples of every imaginable defect is prohibitively expensive. The `generative` module implements a Convolutional Variational Autoencoder trained on nominal defect-free surfaces.
- **Latent Space:** $z = \mu + \sigma \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$
- **Objective:** $\mathcal{L}_{\text{VAE}} = \text{MSE}(x, \hat{x}) + \beta \cdot D_{\text{KL}}\left(\mathcal{N}(\mu, \Sigma) \parallel \mathcal{N}(0, I)\right)$
- **Inference:** Anomalous regions fail reconstruction, yielding a residual heatmap $|x - \hat{x}|$ highlighting defective areas without requiring any segmentation supervision.

---

## 6. Language Module: Transformer Report Encoder
Inspection logs from ultrasonic testing, eddy current, and shift operators are encoded via a custom Transformer Encoder:
- **Mechanism:** Multi-head scaled dot-product self-attention with sinusoidal positional encoding and attention padding masks.
- **Multi-task Heads:** Simultaneously predicts Defect Severity (Negligible, Minor, Major, Critical) and Action Disposition (Pass, Re-Inspect, Rework, Scrap).

---

## 7. Interactive Streamlit Interface
The web application provides an intuitive five-tab diagnostic platform:
1. System Overview & Defect Taxonomy
2. Interactive NumPy Fundamentals & Decision Boundary Studio
3. Vision Inspection Studio with Grad-CAM and mask overlays
4. Generative VAE Anomaly Inspector & Latent Space Explorer
5. Transformer Inspection Report NLP Analyzer

---

## 8. Conclusion & Reproducibility
The system achieves robust classification ($>82\%$ validation accuracy), sharp segmentation boundary extraction, and verified mathematical backpropagation precision ($<10^{-8}$). The modular repository design ensures complete reproducibility with automated dataset synthesis and documented real-world NEU-DET download pipelines.

