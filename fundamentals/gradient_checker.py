"""
Numerical Gradient Checking for NumPy Neural Networks.
Uses two-sided finite difference approximation to verify analytical gradients.
Essential for validating backpropagation implementations.
"""

from typing import Dict, List, Tuple
import numpy as np

from fundamentals.mlp import MLP
from fundamentals.layers import Dense
from fundamentals.losses import Loss


def compute_numerical_gradient(
    mlp: MLP,
    x: np.ndarray,
    y: np.ndarray,
    loss_fn: Loss,
    epsilon: float = 1e-7,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Computes numerical gradient for each Dense layer's W and b using two-sided finite difference:
        dJ/dtheta approx = (J(theta + eps) - J(theta - eps)) / (2 * eps)
    Returns:
        List of (num_grad_W, num_grad_b) for each Dense layer.
    """
    num_grads = []

    for layer in mlp.layers:
        if isinstance(layer, Dense):
            # Compute numerical grad for W
            dW_num = np.zeros_like(layer.W)
            it = np.nditer(layer.W, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                orig_val = layer.W[idx]

                # theta + eps
                layer.W[idx] = orig_val + epsilon
                loss_plus = loss_fn(mlp.forward(x, training=False), y)

                # theta - eps
                layer.W[idx] = orig_val - epsilon
                loss_minus = loss_fn(mlp.forward(x, training=False), y)

                layer.W[idx] = orig_val  # restore
                dW_num[idx] = (loss_plus - loss_minus) / (2.0 * epsilon)
                it.iternext()

            # Compute numerical grad for b
            db_num = np.zeros_like(layer.b)
            it = np.nditer(layer.b, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                orig_val = layer.b[idx]

                layer.b[idx] = orig_val + epsilon
                loss_plus = loss_fn(mlp.forward(x, training=False), y)

                layer.b[idx] = orig_val - epsilon
                loss_minus = loss_fn(mlp.forward(x, training=False), y)

                layer.b[idx] = orig_val  # restore
                db_num[idx] = (loss_plus - loss_minus) / (2.0 * epsilon)
                it.iternext()

            num_grads.append((dW_num, db_num))

    return num_grads


def check_gradients(
    mlp: MLP,
    x: np.ndarray,
    y: np.ndarray,
    loss_fn: Loss,
    epsilon: float = 1e-7,
    tolerance: float = 1e-5,
) -> Dict[str, object]:
    """
    Performs analytical forward/backward and compares with numerical gradients.
    Returns summary dict with maximum relative error and pass/fail boolean.
    """
    # Analytical gradients via backprop
    preds = mlp.forward(x, training=True)
    loss = loss_fn(preds, y)
    loss_grad = loss_fn.backward()
    mlp.backward(loss_grad)

    # Numerical gradients
    num_grads = compute_numerical_gradient(mlp, x, y, loss_fn, epsilon=epsilon)

    dense_layers = [l for l in mlp.layers if isinstance(l, Dense)]
    layer_errors = []
    max_relative_error = 0.0

    for idx, (layer, (dW_num, db_num)) in enumerate(zip(dense_layers, num_grads)):
        dW_ana = layer.dW
        db_ana = layer.db

        # Relative error for W
        diff_W = np.linalg.norm(dW_ana - dW_num)
        norm_W = np.linalg.norm(dW_ana) + np.linalg.norm(dW_num) + 1e-15
        rel_err_W = diff_W / norm_W

        # Relative error for b
        diff_b = np.linalg.norm(db_ana - db_num)
        norm_b = np.linalg.norm(db_ana) + np.linalg.norm(db_num) + 1e-15
        rel_err_b = diff_b / norm_b

        max_rel = max(rel_err_W, rel_err_b)
        if max_rel > max_relative_error:
            max_relative_error = max_rel

        layer_errors.append({
            "layer_index": idx,
            "W_relative_error": float(rel_err_W),
            "b_relative_error": float(rel_err_b),
            "passed": bool(max_rel < tolerance),
        })

    passed = max_relative_error < tolerance

    return {
        "passed": bool(passed),
        "max_relative_error": float(max_relative_error),
        "tolerance": tolerance,
        "layer_reports": layer_errors,
    }

