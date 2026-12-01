"""Demonstrate perceptrons, tensor operations, image SVD and convolution."""

import json
from datetime import datetime, timezone

import numpy as np

from config import OUTPUT_DIR


def predict(inputs, weights, bias):
    """Apply a linear decision rule followed by a step function."""
    scores = inputs @ weights + bias
    return (scores >= 0).astype(int)


def train_perceptron(inputs, targets, learning_rate=0.1, epochs=100):
    weights = np.zeros(inputs.shape[1], dtype=np.float64)
    bias = 0.0
    history = []
    converged = False

    for epoch in range(1, epochs + 1):
        updates = 0

        for sample, target in zip(inputs, targets):
            prediction = int(sample @ weights + bias >= 0)
            error = int(target) - prediction

            if error != 0:
                weights += learning_rate * error * sample
                bias += learning_rate * error
                updates += 1

        # Evaluate all inputs using the final parameters of this epoch.
        predictions = predict(inputs, weights, bias)
        mistakes = int(np.count_nonzero(predictions != targets))

        history.append(
            {
                "epoch": epoch,
                "updates": updates,
                "evaluation_mistakes": mistakes,
            }
        )

        if mistakes == 0:
            converged = True
            break

    predictions = predict(inputs, weights, bias)

    return {
        "weights": weights.tolist(),
        "bias": float(bias),
        "predictions": predictions.tolist(),
        "targets": targets.tolist(),
        "accuracy": float(np.mean(predictions == targets)),
        "epochs_run": len(history),
        "converged": converged,
        "history": history,
    }


def main():
    inputs = np.array(
        [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
        ],
        dtype=np.float64,
    )

    tasks = {
        "AND": np.array([0, 0, 0, 1]),
        "OR": np.array([0, 1, 1, 1]),
        "XOR": np.array([0, 1, 1, 0]),
    }

    results = {}

    for name, targets in tasks.items():
        result = train_perceptron(inputs, targets)
        results[name] = result

        print(f"\n{name}")
        print(f"  Targets:     {result['targets']}")
        print(f"  Predictions: {result['predictions']}")
        print(f"  Accuracy:    {result['accuracy']:.1%}")
        print(f"  Epochs:      {result['epochs_run']}")
        print(f"  Converged:   {result['converged']}")

    # Check the expected mathematical behaviour.
    assert results["AND"]["converged"], "AND should be learnable."
    assert results["OR"]["converged"], "OR should be learnable."
    assert not results["XOR"][
        "converged"
    ], "A single linear perceptron cannot represent XOR."

    now = datetime.now(timezone.utc)
    run_dir = (
        OUTPUT_DIR / "experiments" / f"perceptron_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "experiment": "Single-layer perceptron on logic gates",
        "created_at_utc": now.isoformat(),
        "learning_rate": 0.1,
        "maximum_epochs": 100,
        "initialization": "Zero weights and bias",
        "sample_order": "Fixed truth-table order",
        "inputs": inputs.tolist(),
        "results": results,
        "evaluation_scope": (
            "Accuracy on all four truth-table inputs. "
            "This is a representational-capacity demonstration, "
            "not a held-out generalization evaluation."
        ),
    }

    output_path = run_dir / "results.json"
    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"Saved: {output_path}")


def run_tensor_svd_demo():
    import json
    from datetime import datetime, timezone

    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from config import NEU_IMAGES, OUTPUT_DIR

    # ---------- Tensor operations ----------
    tensor = np.arange(24, dtype=np.float64).reshape(2, 3, 4)

    # One offset per channel, broadcast across batch and feature axes.
    offsets = np.array([10, 20, 30], dtype=np.float64).reshape(1, 3, 1)
    broadcast_result = tensor + offsets

    flattened = tensor.reshape(2, 12)
    restored = flattened.reshape(2, 3, 4)

    vector_a = np.array([1, 2, 3], dtype=np.float64)
    vector_b = np.array([4, 5, 6], dtype=np.float64)
    inner_product = float(vector_a @ vector_b)

    matrix_a = np.arange(6, dtype=np.float64).reshape(2, 3)
    matrix_b = np.arange(12, dtype=np.float64).reshape(3, 4)
    matrix_product = matrix_a @ matrix_b

    assert np.array_equal(tensor, restored)
    assert broadcast_result.shape == tensor.shape
    assert inner_product == 32.0
    assert matrix_product.shape == (2, 4)

    print(f"Original shape: {tensor.shape}")
    print(f"Broadcast offset shape: {offsets.shape}")
    print(f"Broadcast result shape: {broadcast_result.shape}")
    print(f"Flattened shape: {flattened.shape}")
    print(f"Inner product: {inner_product}")
    print(f"Matrix product shape: {matrix_product.shape}")

    # Use an already-inspected validation image for illustration.
    # This is not a training or test-performance experiment.
    candidates = sorted(
        path
        for path in NEU_IMAGES.iterdir()
        if path.stem == "patches_209"
        and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    if len(candidates) != 1:
        raise ValueError("Expected exactly one patches_209 image in NEU_IMAGES.")

    image_path = candidates[0]
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    image = image.astype(np.float64) / 255.0
    height, width = image.shape

    # A = U @ diag(S) @ Vt
    u, singular_values, vt = np.linalg.svd(image, full_matrices=False)

    full_reconstruction = (u * singular_values) @ vt
    reconstruction_error = float(np.max(np.abs(image - full_reconstruction)))

    assert np.allclose(image, full_reconstruction, atol=1e-10, rtol=1e-10)

    total_energy = float(np.sum(singular_values**2))
    if total_energy == 0:
        raise ValueError("SVD energy is zero for this image.")

    ranks = [rank for rank in (5, 10, 25, 50) if rank <= len(singular_values)]

    results = []
    approximations = []

    print("\nSVD EXPERIMENT")
    print(f"Image: {image_path.name}")
    print(f"Image shape: {image.shape}")
    print(f"Full reconstruction max error: {reconstruction_error:.3e}")

    for rank in ranks:
        approximation = (u[:, :rank] * singular_values[:rank]) @ vt[:rank, :]

        # Measure the unmodified approximation; clip only for display.
        mse = float(np.mean((image - approximation) ** 2))
        energy = float(np.sum(singular_values[:rank] ** 2) / total_energy)

        # Number of scalar values needed for U_k, S_k and Vt_k.
        factor_values = rank * (height + width + 1)
        original_values = height * width
        storage_ratio = factor_values / original_values

        results.append(
            {
                "rank": rank,
                "mse": mse,
                "retained_energy_fraction": energy,
                "factor_scalar_count": factor_values,
                "original_scalar_count": original_values,
                "factor_to_original_scalar_ratio": storage_ratio,
            }
        )
        approximations.append(approximation)

        print(
            f"Rank {rank:2d} | MSE: {mse:.6f} | "
            f"Energy: {energy:.2%} | "
            f"Scalar ratio: {storage_ratio:.3f}"
        )

    now = datetime.now(timezone.utc)
    run_dir = (
        OUTPUT_DIR / "experiments" / f"tensor_svd_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "experiment": "Tensor operations and image SVD",
        "created_at_utc": now.isoformat(),
        "tensor_shapes": {
            "original": list(tensor.shape),
            "broadcast_offsets": list(offsets.shape),
            "flattened": list(flattened.shape),
            "matrix_product": list(matrix_product.shape),
        },
        "inner_product": inner_product,
        "image": str(image_path.resolve()),
        "image_height_width": [height, width],
        "full_reconstruction_max_error": reconstruction_error,
        "rank_results": results,
        "notes": [
            "Illustrative decomposition of one validation image.",
            "No classifier training or test evaluation performed.",
            "Scalar ratios assume equal precision per stored value.",
            "Scalar ratios are not PNG/JPEG file-size comparisons.",
            "Retained energy does not measure defect preservation.",
        ],
    }

    (run_dir / "results.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(
        1,
        len(ranks) + 1,
        figsize=(3 * (len(ranks) + 1), 3.5),
    )

    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original")

    for axis, rank, approximation in zip(axes[1:], ranks, approximations):
        axis.imshow(
            np.clip(approximation, 0, 1),
            cmap="gray",
            vmin=0,
            vmax=1,
        )
        axis.set_title(f"Rank {rank}")

    for axis in axes:
        axis.axis("off")

    fig.tight_layout()
    fig.savefig(
        run_dir / "svd_reconstructions.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    cumulative_energy = np.cumsum(singular_values**2) / total_energy

    fig, axis = plt.subplots(figsize=(6, 4))
    axis.plot(
        np.arange(1, len(singular_values) + 1),
        cumulative_energy,
    )
    axis.set_xlabel("Number of retained singular values")
    axis.set_ylabel("Cumulative energy fraction")
    axis.set_title("SVD energy retention")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        run_dir / "svd_energy.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"Results saved: {run_dir}")


def run_convolution_demo():
    import json
    from datetime import datetime

    import numpy as np
    import torch
    import torch.nn.functional as F
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from config import OUTPUT_DIR

    def numpy_conv2d(image, kernel, stride=1, padding=0):
        """Single-channel cross-correlation, matching Conv2d convention."""
        image = np.asarray(image, dtype=np.float64)
        kernel = np.asarray(kernel, dtype=np.float64)

        if image.ndim != 2 or kernel.ndim != 2:
            raise ValueError("Image and kernel must be two-dimensional.")
        if stride < 1 or padding < 0:
            raise ValueError("Invalid stride or padding.")

        padded = np.pad(
            image,
            ((padding, padding), (padding, padding)),
            mode="constant",
        )

        kernel_height, kernel_width = kernel.shape
        output_height = (padded.shape[0] - kernel_height) // stride + 1
        output_width = (padded.shape[1] - kernel_width) // stride + 1

        if output_height <= 0 or output_width <= 0:
            raise ValueError("Kernel is larger than the padded image.")

        output = np.zeros((output_height, output_width), dtype=np.float64)

        for row in range(output_height):
            for column in range(output_width):
                y = row * stride
                x = column * stride
                patch = padded[
                    y : y + kernel_height,
                    x : x + kernel_width,
                ]
                output[row, column] = np.sum(patch * kernel)

        return output

    # Asymmetric inputs help detect indexing and kernel-orientation mistakes.
    image = np.arange(1, 36, dtype=np.float64).reshape(5, 7) / 35
    kernel = np.array(
        [
            [1, 2, 0],
            [-1, 0, 3],
            [2, -2, 1],
        ],
        dtype=np.float64,
    )

    checks = []

    for stride, padding in ((1, 0), (1, 1), (2, 0), (2, 1)):
        actual = numpy_conv2d(image, kernel, stride=stride, padding=padding)

        expected = F.conv2d(
            torch.from_numpy(image)[None, None],
            torch.from_numpy(kernel)[None, None],
            stride=stride,
            padding=padding,
        )[0, 0].numpy()

        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

        max_error = float(np.abs(actual - expected).max())
        checks.append(
            {
                "stride": stride,
                "padding": padding,
                "output_shape": list(actual.shape),
                "max_absolute_error": max_error,
                "passed": True,
            }
        )

        print(
            f"Stride={stride}, padding={padding}"
            f" | Shape={actual.shape}"
            f" | Max error={max_error:.3e} | PASS"
        )

    # A synthetic surface with a bright rectangular region.
    surface = np.zeros((32, 48), dtype=np.float64)
    surface[8:24, 15:33] = 1.0

    blur_kernel = np.ones((3, 3), dtype=np.float64) / 9
    edge_kernel = np.array(
        [
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1],
        ],
        dtype=np.float64,
    )

    blurred = numpy_conv2d(surface, blur_kernel, padding=1)
    edges = numpy_conv2d(surface, edge_kernel, padding=1)
    strided = numpy_conv2d(surface, edge_kernel, stride=2, padding=1)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = OUTPUT_DIR / "experiments" / f"convolution_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    fig, axes = plt.subplots(1, 4, figsize=(15, 4))

    axes[0].imshow(surface, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Synthetic input: 32 × 48")

    axes[1].imshow(blurred, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("3 × 3 averaging filter")

    edge_limit = max(float(np.abs(edges).max()), 1e-12)
    axes[2].imshow(
        edges,
        cmap="coolwarm",
        vmin=-edge_limit,
        vmax=edge_limit,
    )
    axes[2].set_title("Vertical-edge response")

    axes[3].imshow(
        strided,
        cmap="coolwarm",
        vmin=-edge_limit,
        vmax=edge_limit,
    )
    axes[3].set_title(f"Stride 2: {strided.shape[0]} × {strided.shape[1]}")

    for axis in axes:
        axis.axis("off")

    fig.tight_layout()
    preview_path = output_dir / "convolution_demo.png"
    fig.savefig(preview_path, dpi=150)
    plt.close(fig)

    report = {
        "experiment": "NumPy convolution compared with PyTorch",
        "operation": "cross-correlation; kernel is not flipped",
        "dtype": "float64",
        "checks": checks,
        "output_size_formula": (
            "floor((input_size + 2*padding - kernel_size) / stride) + 1"
        ),
        "formula_assumptions": "dilation=1",
        "synthetic_input_shape": list(surface.shape),
        "stride_2_output_shape": list(strided.shape),
        "note": (
            "Educational fixed-filter experiment. No model was trained "
            "and no project dataset or test split was loaded."
        ),
    }

    (output_dir / "results.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nAll four NumPy/PyTorch comparisons passed.")
    print(f"Results saved: {output_dir}")
    print(f"Plot: {preview_path}")


if __name__ == "__main__":
    main()
