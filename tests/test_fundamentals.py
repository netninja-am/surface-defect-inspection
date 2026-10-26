"""
Unit tests and mathematical gradient checks for pure NumPy neural network fundamentals.
"""

import pytest
import numpy as np

from fundamentals.activations import Sigmoid, ReLU, LeakyReLU, Tanh, Softmax
from fundamentals.losses import MSELoss, BinaryCrossEntropyLoss, CategoricalCrossEntropyLoss
from fundamentals.optimizers import SGD, SGDMomentum, RMSprop, Adam
from fundamentals.layers import Dense, Dropout
from fundamentals.mlp import MLP
from fundamentals.gradient_checker import check_gradients


def test_sigmoid_derivative():
    sig = Sigmoid()
    x = np.array([-2.0, 0.0, 2.0], dtype=np.float64)
    out = sig.forward(x)
    eps = 1e-7

    # Finite difference
    num_grad = (sig.forward(x + eps) - sig.forward(x - eps)) / (2 * eps)
    # Restore cache
    sig.forward(x)
    ana_grad = sig.backward(np.ones_like(x))

    rel_error = np.linalg.norm(num_grad - ana_grad) / (np.linalg.norm(num_grad) + np.linalg.norm(ana_grad))
    assert rel_error < 1e-6


def test_relu_and_leaky_relu():
    relu = ReLU()
    x = np.array([-1.5, 0.5, 2.0])
    out = relu.forward(x)
    assert np.allclose(out, [0.0, 0.5, 2.0])
    grad = relu.backward(np.ones_like(x))
    assert np.allclose(grad, [0.0, 1.0, 1.0])

    leaky = LeakyReLU(alpha=0.1)
    out_leaky = leaky.forward(x)
    assert np.allclose(out_leaky, [-0.15, 0.5, 2.0])
    grad_leaky = leaky.backward(np.ones_like(x))
    assert np.allclose(grad_leaky, [0.1, 1.0, 1.0])


def test_softmax_sum_and_backward():
    sm = Softmax()
    x = np.array([[1.0, 2.0, 3.0], [0.5, -0.5, 1.5]])
    probs = sm.forward(x)
    assert np.allclose(np.sum(probs, axis=-1), [1.0, 1.0])

    # Backward pass shape
    d_out = np.random.randn(*x.shape)
    d_in = sm.backward(d_out)
    assert d_in.shape == x.shape


def test_dense_layer_backward():
    dense = Dense(3, 2, init_method="xavier_normal", seed=42)
    x = np.random.randn(4, 3)
    out = dense.forward(x)
    assert out.shape == (4, 2)

    d_out = np.ones((4, 2))
    d_in = dense.backward(d_out)
    assert d_in.shape == (4, 3)
    assert dense.dW.shape == (3, 2)
    assert dense.db.shape == (1, 2)


def test_analytical_vs_numerical_gradients_rigorous():
    """Rigorous gradient check on an end-to-end MLP network."""
    mlp = MLP()
    mlp.add(Dense(3, 6, init_method="he_normal", seed=1))
    mlp.add(Tanh())
    mlp.add(Dense(6, 2, init_method="xavier_normal", seed=2))
    mlp.add(Softmax())

    rng = np.random.default_rng(123)
    x = rng.normal(0, 1, size=(4, 3))
    y = np.array([0, 1, 0, 1])

    loss_fn = CategoricalCrossEntropyLoss()
    report = check_gradients(mlp, x, y, loss_fn, epsilon=1e-7, tolerance=1e-5)

    assert report["passed"], f"Gradient check failed! Max rel error: {report['max_relative_error']}"
    assert report["max_relative_error"] < 1e-5


def test_optimizers_step():
    params = [np.array([1.0, 2.0]), np.array([3.0])]
    grads = [np.array([0.1, 0.2]), np.array([0.3])]

    opts = [SGD(lr=0.1), SGDMomentum(lr=0.1), RMSprop(lr=0.1), Adam(lr=0.1)]
    for opt in opts:
        p_copy = [p.copy() for p in params]
        opt.step(p_copy, grads)
        # Verify params actually changed
        for p_orig, p_new in zip(params, p_copy):
            assert not np.allclose(p_orig, p_new)


def test_mlp_fit_convergence():
    """Verifies MLP training decreases loss on a toy classification problem."""
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, size=(60, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    mlp = MLP()
    mlp.add(Dense(4, 8, seed=42))
    mlp.add(ReLU())
    mlp.add(Dense(8, 2, seed=42))
    mlp.add(Softmax())

    history = mlp.fit(
        X,
        y,
        epochs=20,
        batch_size=16,
        optimizer=Adam(lr=0.05),
        loss_fn=CategoricalCrossEntropyLoss(),
        seed=42,
    )

    assert history["train_loss"][-1] < history["train_loss"][0]
    preds = mlp.predict(X)
    assert preds.shape == (60,)

