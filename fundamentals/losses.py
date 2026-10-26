"""
Loss functions implemented from scratch in pure NumPy.
Includes forward evaluation and gradient computation w.r.t predictions.
"""

from typing import Optional
import numpy as np


class Loss:
    """Base class for NumPy loss functions."""

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        raise NotImplementedError

    def backward(self) -> np.ndarray:
        """Computes dL / dy_pred."""
        raise NotImplementedError

    def __call__(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        return self.forward(y_pred, y_true)


class MSELoss(Loss):
    r"""
    Mean Squared Error loss:
        L = \frac{1}{2N} \sum (y_{pred} - y_{true})^2
        \frac{\partial L}{\partial y_{pred}} = \frac{1}{N} (y_{pred} - y_{true})
    """

    def __init__(self):
        self.y_pred: Optional[np.ndarray] = None
        self.y_true: Optional[np.ndarray] = None

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        self.y_pred = y_pred
        self.y_true = y_true
        diff = y_pred - y_true
        return float(0.5 * np.mean(diff ** 2))

    def backward(self) -> np.ndarray:
        n = self.y_pred.shape[0]
        return (self.y_pred - self.y_true) / n


class BinaryCrossEntropyLoss(Loss):
    r"""
    Binary Cross-Entropy loss with numerical clipping:
        L = -\frac{1}{N} \sum [y \ln(p) + (1-y) \ln(1-p)]
        \frac{\partial L}{\partial p} = \frac{1}{N} \left[ \frac{p - y}{p(1 - p)} \right]
    """

    def __init__(self, eps: float = 1e-15):
        self.eps = eps
        self.y_pred: Optional[np.ndarray] = None
        self.y_true: Optional[np.ndarray] = None

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        self.y_pred = np.clip(y_pred, self.eps, 1.0 - self.eps)
        self.y_true = y_true
        loss = -np.mean(
            self.y_true * np.log(self.y_pred)
            + (1.0 - self.y_true) * np.log(1.0 - self.y_pred)
        )
        return float(loss)

    def backward(self) -> np.ndarray:
        n = self.y_pred.shape[0]
        grad = (self.y_pred - self.y_true) / (self.y_pred * (1.0 - self.y_pred))
        return grad / n


class CategoricalCrossEntropyLoss(Loss):
    r"""
    Categorical Cross-Entropy Loss for multi-class classification.
    Accepts one-hot or class integer indices.
    """

    def __init__(self, eps: float = 1e-15):
        self.eps = eps
        self.probs: Optional[np.ndarray] = None
        self.y_one_hot: Optional[np.ndarray] = None

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        y_pred: probabilities (N, C) summing to 1 across axis=-1
        y_true: (N,) integers or (N, C) one-hot
        """
        self.probs = np.clip(y_pred, self.eps, 1.0 - self.eps)

        if y_true.ndim == 1:
            num_classes = y_pred.shape[-1]
            self.y_one_hot = np.eye(num_classes)[y_true]
        else:
            self.y_one_hot = y_true

        loss = -np.mean(np.sum(self.y_one_hot * np.log(self.probs), axis=-1))
        return float(loss)

    def backward(self) -> np.ndarray:
        n = self.probs.shape[0]
        return -(self.y_one_hot / self.probs) / n

