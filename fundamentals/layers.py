"""
Neural Network Layers implemented from scratch in pure NumPy.
Includes Dense (Linear) layer and Dropout with parameter caching and backpropagation.
"""

from typing import Optional, Tuple
import numpy as np


class Layer:
    """Base class for neural network layers."""

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        raise NotImplementedError

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Dense(Layer):
    r"""
    Fully Connected (Dense) Layer:
        Z = X \cdot W + b
        \frac{\partial L}{\partial X} = \frac{\partial L}{\partial Z} \cdot W^T
        \frac{\partial L}{\partial W} = X^T \cdot \frac{\partial L}{\partial Z}
        \frac{\partial L}{\partial b} = \sum_{row} \frac{\partial L}{\partial Z}
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        init_method: str = "he_normal",
        seed: Optional[int] = None,
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.rng = np.random.default_rng(seed)

        # Weight initialization strategies
        if init_method == "he_normal":
            std = np.sqrt(2.0 / in_features)
            self.W = self.rng.normal(0.0, std, size=(in_features, out_features))
        elif init_method == "he_uniform":
            limit = np.sqrt(6.0 / in_features)
            self.W = self.rng.uniform(-limit, limit, size=(in_features, out_features))
        elif init_method in ("xavier_normal", "glorot_normal"):
            std = np.sqrt(2.0 / (in_features + out_features))
            self.W = self.rng.normal(0.0, std, size=(in_features, out_features))
        elif init_method in ("xavier_uniform", "glorot_uniform"):
            limit = np.sqrt(6.0 / (in_features + out_features))
            self.W = self.rng.uniform(-limit, limit, size=(in_features, out_features))
        else:  # Standard small normal
            self.W = self.rng.normal(0.0, 0.01, size=(in_features, out_features))

        self.b = np.zeros((1, out_features), dtype=np.float64)

        # Gradients
        self.dW: Optional[np.ndarray] = None
        self.db: Optional[np.ndarray] = None

        # Cache for backprop
        self.last_input: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        self.last_input = x
        return np.dot(x, self.W) + self.b

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        # dL/dW = X^T @ d_out
        self.dW = np.dot(self.last_input.T, d_out)
        # dL/db = sum across batch dimension
        self.db = np.sum(d_out, axis=0, keepdims=True)
        # dL/dX = d_out @ W^T
        d_in = np.dot(d_out, self.W.T)
        return d_in

    @property
    def params(self):
        return [self.W, self.b]

    @property
    def grads(self):
        return [self.dW, self.db]


class Dropout(Layer):
    """
    Inverted Dropout layer for regularization during training.
    """

    def __init__(self, drop_rate: float = 0.2, seed: Optional[int] = None):
        self.drop_rate = float(drop_rate)
        self.rng = np.random.default_rng(seed)
        self.mask: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        if training and self.drop_rate > 0.0:
            keep_prob = 1.0 - self.drop_rate
            self.mask = (self.rng.random(size=x.shape) < keep_prob) / keep_prob
            return x * self.mask
        return x

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        if self.mask is not None:
            return d_out * self.mask
        return d_out

