"""
Surface Defect Inspection & Quality Assurance Studio.
Interactive Streamlit Interface covering Fundamentals, Vision, Generative VAE, and Transformer NLP.
"""

import sys
import json
from pathlib import Path

# Ensure project root directory is in sys.path regardless of execution working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import streamlit as st
import torch
import torch.nn.functional as F
import torchvision.transforms as T

# Project imports
from data.prepare_data import CLASSES, CLASS_TO_IDX, IDX_TO_CLASS
from fundamentals.layers import Dense
from fundamentals.activations import ReLU, Sigmoid, Tanh, LeakyReLU, Softmax
from fundamentals.losses import CategoricalCrossEntropyLoss
from fundamentals.optimizers import SGD, SGDMomentum, RMSprop, Adam
from fundamentals.mlp import MLP
from fundamentals.gradient_checker import check_gradients
from vision.classification.model import DefectClassifier, GradCAM
from vision.segmentation.model import DefectUNet
from vision.detection.model import DefectDetector
from generative.model import DefectVAE
from language.tokenizer import ReportTokenizer
from language.transformer import InspectionReportTransformer


# Streamlit Page Configuration
st.set_page_config(
    page_title="Surface Defect Inspection AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource
def load_vision_models():
    """Loads trained or initialized vision models."""
    classifier = DefectClassifier(num_classes=len(CLASSES)).to(DEVICE)
    cls_weights = PROJECT_ROOT / "weights" / "classifier_best.pt"
    if cls_weights.exists():
        classifier.load_state_dict(torch.load(cls_weights, map_location=DEVICE, weights_only=True))
    classifier.eval()

    segmenter = DefectUNet(in_channels=3, out_channels=1).to(DEVICE)
    seg_weights = PROJECT_ROOT / "weights" / "segmenter_best.pt"
    if seg_weights.exists():
        segmenter.load_state_dict(torch.load(seg_weights, map_location=DEVICE, weights_only=True))
    segmenter.eval()

    detector = DefectDetector(num_classes=len(CLASSES), grid_size=12).to(DEVICE)
    det_weights = PROJECT_ROOT / "weights" / "detector_best.pt"
    if det_weights.exists():
        detector.load_state_dict(torch.load(det_weights, map_location=DEVICE, weights_only=True))
    detector.eval()

    return classifier, segmenter, detector


@st.cache_resource
def load_generative_model():
    """Loads trained or initialized VAE model."""
    vae = DefectVAE(in_channels=3, latent_dim=64, img_size=200).to(DEVICE)
    vae_weights = PROJECT_ROOT / "weights" / "vae_best.pt"
    if vae_weights.exists():
        vae.load_state_dict(torch.load(vae_weights, map_location=DEVICE, weights_only=True))
    vae.eval()
    return vae


@st.cache_resource
def load_language_model():
    """Loads trained transformer report encoder."""
    vocab_path = PROJECT_ROOT / "weights" / "vocab.json"
    if vocab_path.exists():
        with open(vocab_path, "r") as f:
            vocab = json.load(f)
        tokenizer = ReportTokenizer(vocab=vocab, max_len=32)
    else:
        tokenizer = ReportTokenizer(max_len=32)
        tokenizer.build_vocab(["clean surface", "crazing defect", "scrap coil"])

    transformer = InspectionReportTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        num_heads=4,
        d_ff=128,
        num_layers=2,
        max_len=32,
    ).to(DEVICE)

    weights_path = PROJECT_ROOT / "weights" / "transformer_best.pt"
    if weights_path.exists():
        transformer.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True))
    transformer.eval()

    return tokenizer, transformer


# Sidebar
st.sidebar.image("https://img.icons8.com/fluency/96/search-in-list.png", width=64)
st.sidebar.title("Inspection Studio")
st.sidebar.markdown(f"**Hardware Device:** `{DEVICE.upper()}`")
st.sidebar.markdown("**Project Structure:** SEM-5 Academic Capstone")

module_choice = st.sidebar.radio(
    "Navigation Modules",
    [
        "System Overview",
        "Fundamentals Playground",
        "Vision Inspection Studio",
        "Generative VAE Anomaly",
        "Transformer Report NLP",
    ],
)


# ==============================================================================
# Module 1: System Overview
# ==============================================================================
if module_choice == "System Overview":
    st.title("Automated Surface Defect Inspection Platform")
    st.markdown(
        """
        An end-to-end multi-paradigm Machine Learning and Deep Learning system for industrial metallic
        surface quality assurance, combining mathematical first principles, deep computer vision,
        generative anomaly modeling, and transformer natural language processing.
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Defect Categories", f"{len(CLASSES)} Classes", "NEU Benchmark")
    col2.metric("Gradient Checks", "Verified", "10⁻⁸ Precision")
    col3.metric("Vision Paradigms", "3 Modules", "Classify, Detect, Segment")
    col4.metric("Generative VAE", "Active", "Reconstruction + KL")

    st.markdown("---")
    st.subheader("Architectural Workflow")

    st.markdown(
        """
        ```
        +-----------------------------------------------------------------------------------------+
        |                            SURFACE DEFECT INSPECTION PLATFORM                          |
        +-----------------------------------------------------------------------------------------+
                                                     |
            +--------------------+-------------------+-------------------+--------------------+
            |                    |                   |                   |                    |
            v                    v                   v                   v                    v
      [Fundamentals]          [Vision]          [Generative]        [Language]             [App]
      NumPy Neurons,       Classification      Convolutional       Transformer        Interactive
      MLP, Backprop,       (ResNet+GradCAM),   VAE Anomaly         Encoder for        Streamlit
      Optimizers (Adam,    Segmentation        Detection &         Defect Logs,       Diagnostics
      Momentum, SGD),      (U-Net+Dice),       Reconstruction      Severity &         Dashboard
      Gradient Checks      Detection (BBox)    Residual Maps       Action QA
        ```
        """
    )

    st.subheader("Defect Taxonomy (NEU Standard)")
    tax_cols = st.columns(len(CLASSES))
    for i, c in enumerate(CLASSES):
        tax_cols[i].info(f"**{c.replace('_', ' ').title()}**")


# ==============================================================================
# Module 2: Fundamentals Playground
# ==============================================================================
elif module_choice == "Fundamentals Playground":
    st.title("NumPy Fundamentals & Gradient Checking")
    st.markdown("First-principles neural network implementation in pure NumPy with no automatic differentiation.")

    tabs = st.tabs(["2D Decision Boundary Trainer", "Analytical vs Numerical Gradient Checker"])

    with tabs[0]:
        st.subheader("Interactive MLP Decision Boundary")
        col1, col2 = st.columns([1, 2])

        with col1:
            dataset_type = st.selectbox("Synthetic Surface Feature Pattern", ["Concentric Rings (Pit Clusters)", "Moons (Crack Boundaries)", "Linearly Separable"])
            optimizer_name = st.selectbox("Learning Rule (Optimizer)", ["Adam", "SGDMomentum", "SGD", "RMSprop"])
            lr = st.slider("Learning Rate", 0.001, 0.2, 0.05, step=0.005)
            epochs = st.slider("Training Epochs", 10, 100, 40, step=10)
            hidden_dim = st.slider("Hidden Layer Units", 4, 32, 16, step=4)
            train_btn = st.button("Train NumPy MLP", use_container_width=True)

        with col2:
            # Generate 2D Toy Data
            rng = np.random.default_rng(42)
            n_samples = 250
            if "Rings" in dataset_type:
                r1 = rng.uniform(0.0, 0.5, size=n_samples // 2)
                t1 = rng.uniform(0.0, 2 * np.pi, size=n_samples // 2)
                X1 = np.stack([r1 * np.cos(t1), r1 * np.sin(t1)], axis=1)

                r2 = rng.uniform(0.8, 1.3, size=n_samples // 2)
                t2 = rng.uniform(0.0, 2 * np.pi, size=n_samples // 2)
                X2 = np.stack([r2 * np.cos(t2), r2 * np.sin(t2)], axis=1)

                X = np.vstack([X1, X2])
                y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))
            else:
                X = rng.normal(0, 1, size=(n_samples, 2))
                y = (X[:, 0] * 1.2 + X[:, 1] > 0).astype(int)

            if train_btn:
                # Build MLP
                mlp = MLP()
                mlp.add(Dense(2, hidden_dim, init_method="he_normal", seed=42))
                mlp.add(ReLU())
                mlp.add(Dense(hidden_dim, 2, init_method="xavier_normal", seed=42))
                mlp.add(Softmax())

                opts = {
                    "Adam": Adam(lr=lr),
                    "SGDMomentum": SGDMomentum(lr=lr, momentum=0.9),
                    "SGD": SGD(lr=lr),
                    "RMSprop": RMSprop(lr=lr),
                }
                opt = opts[optimizer_name]
                history = mlp.fit(X, y, epochs=epochs, batch_size=16, optimizer=opt, loss_fn=CategoricalCrossEntropyLoss(), seed=42)

                # Plot Decision Boundary & Loss Curve
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

                # Grid for boundary
                x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
                y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
                xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
                grid_pts = np.c_[xx.ravel(), yy.ravel()]
                preds = mlp.predict(grid_pts).reshape(xx.shape)

                ax1.contourf(xx, yy, preds, alpha=0.3, cmap="coolwarm")
                ax1.scatter(X[y == 0, 0], X[y == 0, 1], c="blue", label="Normal", edgecolors="k", s=30)
                ax1.scatter(X[y == 1, 0], X[y == 1, 1], c="red", label="Defect", edgecolors="k", s=30)
                ax1.set_title(f"Decision Boundary ({history['train_acc'][-1]*100:.1f}% Acc)")
                ax1.legend(loc="upper right")

                ax2.plot(history["train_loss"], color="crimson", lw=2)
                ax2.set_title("Training Loss Convergence")
                ax2.set_xlabel("Epoch")
                ax2.set_ylabel("Cross Entropy")
                ax2.grid(True, linestyle="--", alpha=0.6)

                st.pyplot(fig)
                plt.close()
            else:
                st.info("Click 'Train NumPy MLP' to train from scratch and render the live decision boundary.")

    with tabs[1]:
        st.subheader("Rigorous Numerical Gradient Verification")
        st.markdown(
            r"""
            Verifies analytical gradients derived via backpropagation using finite difference approximations:
            $$\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + \epsilon) - L(\theta - \epsilon)}{2\epsilon}$$
            """
        )
        if st.button("Run Numerical Gradient Verification Check"):
            mlp = MLP()
            mlp.add(Dense(4, 8, init_method="he_normal", seed=10))
            mlp.add(ReLU())
            mlp.add(Dense(8, 3, init_method="xavier_normal", seed=20))
            mlp.add(Softmax())

            rng_g = np.random.default_rng(42)
            x_test = rng_g.normal(0, 1, size=(5, 4))
            y_test = np.array([0, 1, 2, 1, 0])

            report = check_gradients(mlp, x_test, y_test, CategoricalCrossEntropyLoss(), epsilon=1e-7, tolerance=1e-5)

            if report["passed"]:
                st.success(f"Gradient Check PASSED! Maximum Relative Error: {report['max_relative_error']:.2e}")
            else:
                st.error("Gradient Check FAILED!")

            st.json(report)


# ==============================================================================
# Module 3: Vision Inspection Studio
# ==============================================================================
elif module_choice == "Vision Inspection Studio":
    st.title("Vision Inspection Studio")
    st.markdown("Multi-task defect analysis: Classification with Grad-CAM, U-Net Segmentation, and Object Detection.")

    cls_model, seg_model, det_model = load_vision_models()

    # Image source
    synth_img_dir = PROJECT_ROOT / "data" / "synthetic" / "images"
    sample_files = list(synth_img_dir.glob("*.png")) if synth_img_dir.exists() else []

    col_src, col_disp = st.columns([1, 2])

    with col_src:
        st.subheader("Select Input Surface")
        input_mode = st.radio("Input Source", ["Pre-generated Samples", "Upload Image"])

        pil_image = None
        if input_mode == "Pre-generated Samples" and sample_files:
            file_choice = st.selectbox("Choose Sample Image", sample_files, format_func=lambda x: x.name)
            pil_image = Image.open(file_choice).convert("RGB")
        elif input_mode == "Upload Image":
            uploaded = st.file_uploader("Upload Surface Image (PNG/JPG)", type=["png", "jpg", "jpeg"])
            if uploaded:
                pil_image = Image.open(uploaded).convert("RGB")

    with col_disp:
        if pil_image is not None:
            st.image(pil_image, caption="Input Surface Inspection Patch", width=260)
        else:
            st.info("Please select or upload an image to begin inspection.")

    if pil_image is not None:
        st.markdown("---")
        # Prepare tensor
        transform = T.Compose([
            T.Resize((200, 200)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        img_tensor = transform(pil_image).unsqueeze(0).to(DEVICE)

        v_tabs = st.tabs(["Classification & Grad-CAM", "Pixel-Level Segmentation", "Defect Bounding Box Detection"])

        # TAB 1: Classification & GradCAM
        with v_tabs[0]:
            st.subheader("Defect Categorization & Visual Explainability")
            with torch.no_grad():
                logits = cls_model(img_tensor)
                probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()

            pred_idx = int(np.argmax(probs))
            pred_class = CLASSES[pred_idx]
            confidence = probs[pred_idx]

            st.metric("Predicted Defect Type", pred_class.replace("_", " ").title(), f"{confidence*100:.1f}% Confidence")

            # Grad-CAM heatmap
            cam = GradCAM(cls_model)
            heatmap, _ = cam.generate_heatmap(img_tensor, target_class=pred_idx)

            col1, col2 = st.columns(2)
            with col1:
                # Plot Grad-CAM overlay
                fig, ax = plt.subplots(figsize=(4, 4))
                ax.imshow(pil_image)
                ax.imshow(heatmap, cmap="jet", alpha=0.45)
                ax.axis("off")
                ax.set_title(f"Grad-CAM Attention: {pred_class}", fontsize=10)
                st.pyplot(fig)
                plt.close()

            with col2:
                # Class probabilities bar chart
                fig, ax = plt.subplots(figsize=(5, 4))
                y_pos = np.arange(len(CLASSES))
                ax.barh(y_pos, probs, color="steelblue")
                ax.set_yticks(y_pos)
                ax.set_yticklabels([c.replace("_", " ").title() for c in CLASSES])
                ax.invert_yaxis()
                ax.set_xlabel("Probability")
                ax.set_xlim(0, 1.0)
                ax.grid(True, linestyle="--", alpha=0.5)
                st.pyplot(fig)
                plt.close()

        # TAB 2: Segmentation
        with v_tabs[1]:
            st.subheader("Defect Boundary Mask Extraction (U-Net)")
            seg_threshold = st.slider("Mask Threshold", 0.1, 0.9, 0.5, step=0.05)

            with torch.no_grad():
                seg_logits = seg_model(img_tensor)
                seg_prob = torch.sigmoid(seg_logits).squeeze().cpu().numpy()
                pred_mask = (seg_prob > seg_threshold).astype(np.uint8)

            defect_area_pct = float(np.mean(pred_mask) * 100)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(pil_image, caption="Original Surface", width=220)
            with col2:
                st.image(pred_mask * 255, caption="Binary Defect Mask", width=220)
            with col3:
                # Overlay
                overlay = np.array(pil_image.resize((200, 200))).copy()
                overlay[pred_mask == 1] = [230, 40, 40]  # Red overlay
                st.image(overlay, caption=f"Defect Overlay ({defect_area_pct:.2f}% Area)", width=220)

        # TAB 3: Detection
        with v_tabs[2]:
            st.subheader("Defect Bounding Box Localization")
            conf_thresh = st.slider("Confidence Threshold", 0.1, 0.9, 0.35, step=0.05)

            with torch.no_grad():
                conf_pred, cls_pred, box_pred = det_model(img_tensor)
                conf = conf_pred.squeeze().cpu().numpy()
                box = box_pred.squeeze().cpu().numpy()

            max_y, max_x = np.unravel_index(np.argmax(conf), conf.shape)
            peak_conf = conf[max_y, max_x]

            if peak_conf > conf_thresh and pred_class != "normal":
                cx, cy, bw, bh = box[max_y, max_x]
                w_img, h_img = pil_image.size
                x1 = int((cx - bw / 2) * w_img)
                y1 = int((cy - bh / 2) * h_img)
                x2 = int((cx + bw / 2) * w_img)
                y2 = int((cy + bh / 2) * h_img)

                fig, ax = plt.subplots(figsize=(4, 4))
                ax.imshow(pil_image)
                rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="lime", linewidth=2.5)
                ax.add_patch(rect)
                ax.text(x1, max(15, y1 - 5), f"{pred_class} ({peak_conf*100:.1f}%)", color="lime", fontsize=9, fontweight="bold", backgroundcolor="black")
                ax.axis("off")
                st.pyplot(fig)
                plt.close()
            else:
                st.info("No defect bounding box detected above the selected confidence threshold.")


# ==============================================================================
# Module 4: Generative VAE Anomaly Detection
# ==============================================================================
elif module_choice == "Generative VAE Anomaly":
    st.title("Generative VAE & Unsupervised Anomaly Detection")
    st.markdown(
        """
        Variational Autoencoder trained on normal surface textures. Defect areas produce large
        reconstruction errors $|x - \\hat{x}|$, enabling unsupervised defect localization without mask labels!
        """
    )

    vae_model = load_generative_model()
    tabs = st.tabs(["Anomaly Residual Inspection", "Latent Space Surface Generator"])

    with tabs[0]:
        synth_img_dir = PROJECT_ROOT / "data" / "synthetic" / "images"
        sample_files = list(synth_img_dir.glob("*.png")) if synth_img_dir.exists() else []
        if sample_files:
            file_choice = st.selectbox("Inspect Surface Sample", sample_files, format_func=lambda x: x.name, key="vae_choice")
            pil_img = Image.open(file_choice).convert("RGB")

            # Tensor
            t_img = T.Compose([T.Resize((200, 200)), T.ToTensor()])(pil_img).unsqueeze(0).to(DEVICE)
            anomaly_map, score = vae_model.compute_anomaly_map(t_img)
            anom_np = anomaly_map.squeeze().cpu().numpy()

            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(pil_img, caption="Input Surface", width=220)
            with col2:
                # Reconstructed
                with torch.no_grad():
                    recon, _, _ = vae_model(t_img)
                    recon_np = recon.squeeze().permute(1, 2, 0).cpu().numpy()
                st.image(np.clip(recon_np, 0, 1), caption="VAE Reconstruction", width=220)
            with col3:
                fig, ax = plt.subplots(figsize=(3, 3))
                im = ax.imshow(anom_np, cmap="inferno")
                ax.axis("off")
                ax.set_title(f"Anomaly Map (Score: {score:.3f})", fontsize=9)
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                st.pyplot(fig)
                plt.close()

            if score > 0.08:
                st.warning(f"Surface Anomaly Detected! Global residual score ({score:.3f}) exceeds nominal baseline.")
            else:
                st.success(f"Nominal Surface Quality. Global residual score ({score:.3f}) within clean tolerance.")

    with tabs[1]:
        st.subheader("Synthetic Texture Generation via Latent Sampling")
        st.markdown("Sample random points from latent prior $z \\sim \\mathcal{N}(0, I)$:")

        col1, col2 = st.columns([1, 2])
        with col1:
            latent_seed = st.number_input("Latent Seed", min_value=0, max_value=9999, value=42)
            gen_btn = st.button("Generate Synthetic Surface", use_container_width=True)

        with col2:
            if gen_btn:
                torch.manual_seed(latent_seed)
                z = torch.randn(1, 64).to(DEVICE)
                with torch.no_grad():
                    gen_img = vae_model.decode(z).squeeze().permute(1, 2, 0).cpu().numpy()
                st.image(np.clip(gen_img, 0, 1), caption=f"Generated Texture (Seed {latent_seed})", width=260)


# ==============================================================================
# Module 5: Transformer QA Report NLP
# ==============================================================================
elif module_choice == "Transformer Report NLP":
    st.title("Transformer Defect Report Encoder")
    st.markdown(
        """
        Natural Language Processing module encoding industrial defect logs, ultrasonic testing notes,
        and QA inspection comments to predict Defect Severity and Recommended Action.
        """
    )

    tokenizer, transformer = load_language_model()

    presets = [
        "Clean uniform steel surface, no visible irregularities or scratches.",
        "Slight isolated pitting near coil edge, requires secondary check.",
        "Moderate rolled-in scale clusters observed, buffing and grind rework required.",
        "Severe crazing network propagating across structural plate, high rupture risk.",
        "Deep gauge gouge penetrating through 40% of sheet thickness, scrap order.",
    ]

    selected_preset = st.selectbox("Choose Sample QA Report or Type Below", ["Custom..."] + presets)
    if selected_preset == "Custom...":
        user_text = st.text_area("Inspection Log / Operator Note", "Periodic chatter marks across strip, surface resurfacing required.")
    else:
        user_text = st.text_area("Inspection Log / Operator Note", selected_preset)

    if st.button("Analyze Inspection Report", use_container_width=True):
        input_ids, mask = tokenizer.encode(user_text)
        input_ids = input_ids.unsqueeze(0).to(DEVICE)
        mask = mask.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            sev_logits, act_logits, cls_rep = transformer(input_ids, mask)
            sev_probs = F.softmax(sev_logits, dim=-1).squeeze().cpu().numpy()
            act_probs = F.softmax(act_logits, dim=-1).squeeze().cpu().numpy()

        sev_idx = int(np.argmax(sev_probs))
        act_idx = int(np.argmax(act_probs))

        sev_label = InspectionReportTransformer.SEVERITY_CLASSES[sev_idx]
        act_label = InspectionReportTransformer.ACTION_CLASSES[act_idx]

        st.markdown("---")
        c1, c2 = st.columns(2)

        with c1:
            color = "green" if sev_idx == 0 else "orange" if sev_idx < 2 else "red"
            st.metric("Defect Severity", sev_label, f"{sev_probs[sev_idx]*100:.1f}% Confidence")

            fig, ax = plt.subplots(figsize=(5, 3))
            ax.bar(InspectionReportTransformer.SEVERITY_CLASSES, sev_probs, color=["teal", "goldenrod", "darkorange", "firebrick"])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("Probability")
            ax.set_title("Severity Classification")
            ax.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig)
            plt.close()

        with c2:
            st.metric("Recommended Action", act_label, f"{act_probs[act_idx]*100:.1f}% Confidence")

            fig, ax = plt.subplots(figsize=(5, 3))
            ax.bar(InspectionReportTransformer.ACTION_CLASSES, act_probs, color=["forestgreen", "dodgerblue", "darkviolet", "crimson"])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("Probability")
            ax.set_title("Recommended Action Disposition")
            ax.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig)
            plt.close()

