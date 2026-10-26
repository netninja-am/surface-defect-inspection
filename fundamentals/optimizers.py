"""
NumPy Optimization Algorithms implemented from first principles.
Includes:
- Vanilla SGD
- SGD with Momentum
- RMSprop
- Adam (Adaptive Moment Estimation with bias corrections)
"""

from typing import Dict, List, Tuple
import numpy as np


class Optimizer:
    """Base class for all first-order gradient optimizers."""

    def __init__(self, lr: float = 0.001):
        self.lr = float(lr)
        self.iteration: int = 0

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    r"""
    Stochastic Gradient Descent:
        \theta \leftarrow \theta - \eta \nabla L(\theta)
    """

    def __init__(self, lr: float = 0.01, decay: float = 0.0):
        super().__init__(lr=lr)
        self.decay = float(decay)

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        self.iteration += 1
        current_lr = self.lr / (1.0 + self.decay * self.iteration)
        for p, g in zip(params, grads):
            p -= current_lr * g


class SGDMomentum(Optimizer):
    r"""
    Stochastic Gradient Descent with Momentum:
        v \leftarrow \beta v + (1 - \beta) \nabla L
        \theta \leftarrow \theta - \eta v
    """

    def __init__(self, lr: float = 0.01, momentum: float = 0.9):
        super().__init__(lr=lr)
        self.momentum = float(momentum)
        self.velocities: List[np.ndarray] = []

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        self.iteration += 1
        if not self.velocities:
            self.velocities = [np.zeros_like(p) for p in params]

        for p, g, v in zip(params, grads, self.velocities):
            v[:] = self.momentum * v + (1.0 - self.momentum) * g
            p -= self.lr * v


class RMSprop(Optimizer):
    r"""
    Root Mean Square Propagation:
        s \leftarrow \gamma s + (1 - \gamma) g^2
        \theta \leftarrow \theta - \frac{\eta}{\sqrt{s + \epsilon}} g
    """

    def __init__(self, lr: float = 0.001, gamma: float = 0.99, eps: float = 1e-8):
        super().__init__(lr=lr)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.s_cache: List[np.ndarray] = []

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        self.iteration += 1
        if not self.s_cache:
            self.s_cache = [np.zeros_like(p) for p in params]

        for p, g, s in zip(params, grads, self.s_cache):
            s[:] = self.gamma * s + (1.0 - self.gamma) * (g ** 2)
            p -= self.lr * g / (np.sqrt(s) + self.eps)


class Adam(Optimizer):
    r"""
    Adam (Adaptive Moment Estimation):
        m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
        v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
        \hat{m}_t = \frac{m_t}{1 - \beta_1^t}
        \hat{v}_t = \frac{v_t}{1 - \beta_2^t}
        \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t
    """

    def __init__(
        self,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        super().__init__(lr=lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.m: List[np.ndarray] = []
        self.v: List[np.ndarray] = []

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        self.iteration += 1
        if not self.m:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]

        # Bias corrections
        correction1 = 1.0 - (self.beta1 ** self.iteration)
        correction2 = 1.0 - (self.beta2 ** self.iteration)

        for p, g, m_arr, v_arr in zip(params, grads, self.m, self.v):
            # First moment update
            m_arr[:] = self.beta1 * m_arr + (1.0 - self.beta1) * g
            # Second moment update
            v_arr[:] = self.beta2 * v_arr + (1.0 - self.beta2) * (g ** 2)

            # Corrected moments
            m_hat = m_arr / correction1
            v_hat = v_arr / correction2

            # Parameter update
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

