"""
Fundamentals Package: Pure NumPy Implementation of Neurons, Layers, MLP,
Activation Functions, Optimizers, and Numerical Gradient Checking.
"""

from fundamentals.activations import Activation, Sigmoid, ReLU, LeakyReLU, Tanh, Softmax
from fundamentals.losses import Loss, MSELoss, BinaryCrossEntropyLoss, CategoricalCrossEntropyLoss
from fundamentals.optimizers import Optimizer, SGD, SGDMomentum, RMSprop, Adam
from fundamentals.layers import Dense, Dropout
from fundamentals.mlp import MLP
from fundamentals.gradient_checker import check_gradients, compute_numerical_gradient

__all__ = [
    "Activation",
    "Sigmoid",
    "ReLU",
    "LeakyReLU",
    "Tanh",
    "Softmax",
    "Loss",
    "MSELoss",
    "BinaryCrossEntropyLoss",
    "CategoricalCrossEntropyLoss",
    "Optimizer",
    "SGD",
    "SGDMomentum",
    "RMSprop",
    "Adam",
    "Dense",
    "Dropout",
    "MLP",
    "check_gradients",
    "compute_numerical_gradient",
]

