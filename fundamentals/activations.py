"""
Fundamental Activation Functions implemented from first principles in pure NumPy.
Includes forward pass and exact analytical derivatives for backpropagation.
"""

from typing import Tuple
import numpy as np


class Activation:
    """Base class for NumPy activations."""

    def __init__(self):
        self.last_input: np.ndarray = None
        self.last_output: np.ndarray = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        """Computes gradient dL/dx given upstream gradient dL/d_out."""
        raise NotImplementedError

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)


class Sigmoid(Activation):
    r"""
    Sigmoid activation function:
        \sigma(x) = \frac{1}{1 + e^{-x}}
        \frac{d\sigma}{dx} = \sigma(x)(1 - \sigma(x))
    """

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.last_input = x
        # Numerically stable sigmoid to prevent overflow
        pos_mask = x >= 0
        neg_mask = ~pos_mask
        out = np.zeros_like(x, dtype=np.float64)
        out[pos_mask] = 1.0 / (1.0 + np.exp(-x[pos_mask]))
        exp_neg = np.exp(x[neg_mask])
        out[neg_mask] = exp_neg / (1.0 + exp_neg)
        self.last_output = out
        return out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        sig = self.last_output
        return d_out * sig * (1.0 - sig)


class ReLU(Activation):
    r"""
    Rectified Linear Unit:
        ReLU(x) = \max(0, x)
        \frac{dReLU}{dx} = 1 if x > 0 else 0
    """

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.last_input = x
        self.last_output = np.maximum(0.0, x)
        return self.last_output

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        dx = np.where(self.last_input > 0.0, 1.0, 0.0)
        return d_out * dx


class LeakyReLU(Activation):
    r"""
    Leaky ReLU activation function:
        LeakyReLU(x) = x if x > 0 else \alpha * x
    """

    def __init__(self, alpha: float = 0.01):
        super().__init__()
        self.alpha = float(alpha)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.last_input = x
        self.last_output = np.where(x > 0.0, x, self.alpha * x)
        return self.last_output

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        dx = np.where(self.last_input > 0.0, 1.0, self.alpha)
        return d_out * dx


class Tanh(Activation):
    r"""
    Hyperbolic Tangent activation function:
        \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
        \frac{d\tanh}{dx} = 1 - \tanh^2(x)
    """

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.last_input = x
        self.last_output = np.tanh(x)
        return self.last_output

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        return d_out * (1.0 - self.last_output ** 2)


class Softmax(Activation):
    r"""
    Softmax activation function along the last dimension:
        S_i = \frac{e^{x_i - \max(x)}}{\sum_j e^{x_j - \max(x)}}
    """

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.last_input = x
        # Subtract max for numerical stability
        shifted = x - np.max(x, axis=-1, keepdims=True)
        exp_shifted = np.exp(shifted)
        self.last_output = exp_shifted / np.sum(exp_shifted, axis=-1, keepdims=True)
        return self.last_output

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        r"""
        Softmax vector Jacobian product:
        dL/dx = s * (dL/ds - \sum_k (dL/ds_k * s_k))
        """
        s = self.last_output
        sum_sd = np.sum(d_out * s, axis=-1, keepdims=True)
        return s * (d_out - sum_sd)
