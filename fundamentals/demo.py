"""
Demo script for the fundamentals module:
1. Verifies exact analytical vs numerical gradients on an MLP.
2. Trains MLPs using SGD, SGDMomentum, RMSprop, and Adam on surface defect feature data.
3. Compares convergence rates and logs metrics.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from fundamentals.activations import ReLU, Softmax
from fundamentals.layers import Dense
from fundamentals.losses import CategoricalCrossEntropyLoss
from fundamentals.optimizers import SGD, SGDMomentum, RMSprop, Adam
from fundamentals.mlp import MLP
from fundamentals.gradient_checker import check_gradients


def generate_synthetic_defect_features(
    n_samples: int = 600, n_classes: int = 4, n_features: int = 8, seed: int = 42
):
    """
    Generates synthetic texture feature vectors representing surface defects
    (e.g., GLCM texture features: contrast, energy, homogeneity, entropy).
    """
    rng = np.random.default_rng(seed)
    # Class centroids in feature space
    centroids = rng.uniform(-2.0, 2.0, size=(n_classes, n_features))
    X = []
    y = []

    samples_per_class = n_samples // n_classes
    for c in range(n_classes):
        cluster = centroids[c] + rng.normal(0.0, 0.6, size=(samples_per_class, n_features))
        labels = np.full((samples_per_class,), c, dtype=int)
        X.append(cluster)
        y.append(labels)

    X = np.vstack(X)
    y = np.concatenate(y)

    # Shuffle
    indices = rng.permutation(len(X))
    X = X[indices]
    y = y[indices]

    # Standardize
    X = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-8)
    return X, y


def run_gradient_verification():
    print("=" * 60)
    print("Phase 1: Rigorous Numerical Gradient Verification")
    print("=" * 60)

    mlp = MLP()
    mlp.add(Dense(4, 8, init_method="he_normal", seed=10))
    mlp.add(ReLU())
    mlp.add(Dense(8, 3, init_method="xavier_normal", seed=20))
    mlp.add(Softmax())

    rng = np.random.default_rng(42)
    x_test = rng.normal(0, 1, size=(5, 4))
    y_test = np.array([0, 1, 2, 1, 0])

    loss_fn = CategoricalCrossEntropyLoss()
    report = check_gradients(mlp, x_test, y_test, loss_fn, epsilon=1e-7, tolerance=1e-5)

    print(f"Gradient Check Result: {'PASSED' if report['passed'] else 'FAILED'}")
    print(f"Max Relative Error: {report['max_relative_error']:.2e} (Tolerance: {report['tolerance']})")
    for r in report["layer_reports"]:
        print(f"  Dense Layer {r['layer_index']}: dW Error = {r['W_relative_error']:.2e}, db Error = {r['b_relative_error']:.2e}")

    assert report["passed"], "Gradient check failed!"
    print("Analytical gradients verified with mathematical precision.\n")


def run_optimizer_benchmark():
    print("=" * 60)
    print("Phase 2: Learning Rule Comparison (SGD vs Momentum vs RMSprop vs Adam)")
    print("=" * 60)

    X, y = generate_synthetic_defect_features(n_samples=800, n_classes=4, n_features=8)
    # 80/20 train/val split
    n_train = int(0.8 * len(X))
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    optimizers = {
        "SGD (lr=0.05)": SGD(lr=0.05),
        "Momentum (lr=0.05, beta=0.9)": SGDMomentum(lr=0.05, momentum=0.9),
        "RMSprop (lr=0.01)": RMSprop(lr=0.01),
        "Adam (lr=0.01)": Adam(lr=0.01),
    }

    results = {}
    epochs = 40

    for name, opt in optimizers.items():
        mlp = MLP()
        mlp.add(Dense(8, 16, init_method="he_normal", seed=42))
        mlp.add(ReLU())
        mlp.add(Dense(16, 4, init_method="xavier_normal", seed=42))
        mlp.add(Softmax())

        loss_fn = CategoricalCrossEntropyLoss()
        history = mlp.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=32,
            optimizer=opt,
            loss_fn=loss_fn,
            val_data=(X_val, y_val),
            seed=42,
        )

        final_train_acc = history["train_acc"][-1]
        final_val_acc = history["val_acc"][-1]
        final_loss = history["train_loss"][-1]
        results[name] = {
            "final_train_acc": final_train_acc,
            "final_val_acc": final_val_acc,
            "final_loss": final_loss,
            "history": history,
        }

        print(f"[{name:28s}] Train Acc: {final_train_acc*100:5.1f}% | Val Acc: {final_val_acc*100:5.1f}% | Loss: {final_loss:.4f}")

    print("=" * 60)
    return results


if __name__ == "__main__":
    run_gradient_verification()
    run_optimizer_benchmark()

