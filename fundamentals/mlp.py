"""
Multilayer Perceptron (MLP) architecture built from scratch in NumPy.
Supports flexible layer specifications, various loss functions, optimizers,
training loops, mini-batching, validation monitoring, and inference.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from fundamentals.layers import Dense, Dropout
from fundamentals.activations import Activation, Sigmoid, ReLU, LeakyReLU, Tanh, Softmax
from fundamentals.losses import Loss, MSELoss, BinaryCrossEntropyLoss, CategoricalCrossEntropyLoss
from fundamentals.optimizers import Optimizer, SGD, SGDMomentum, Adam


class MLP:
    """
    Multilayer Perceptron supporting arbitrary hidden dimensions and activations.
    """

    def __init__(self):
        self.layers: List[Union[Dense, Activation, Dropout]] = []

    def add(self, component: Union[Dense, Activation, Dropout]) -> "MLP":
        self.layers.append(component)
        return self

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        out = x
        for layer in self.layers:
            if isinstance(layer, (Dense, Dropout)):
                out = layer.forward(out, training=training)
            elif isinstance(layer, Activation):
                out = layer.forward(out)
            else:
                out = layer(out)
        return out

    def backward(self, loss_grad: np.ndarray) -> None:
        d_out = loss_grad
        for layer in reversed(self.layers):
            d_out = layer.backward(d_out)

    def get_params_and_grads(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        params = []
        grads = []
        for layer in self.layers:
            if isinstance(layer, Dense):
                params.extend(layer.params)
                grads.extend(layer.grads)
        return params, grads

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 50,
        batch_size: int = 32,
        optimizer: Optional[Optimizer] = None,
        loss_fn: Optional[Loss] = None,
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        seed: int = 42,
    ) -> Dict[str, List[float]]:
        """
        Train the MLP using mini-batch gradient descent.
        """
        if optimizer is None:
            optimizer = Adam(lr=0.001)
        if loss_fn is None:
            loss_fn = (
                CategoricalCrossEntropyLoss()
                if y_train.ndim > 1 and y_train.shape[-1] > 1
                else MSELoss()
            )

        rng = np.random.default_rng(seed)
        num_samples = X_train.shape[0]

        history: Dict[str, List[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

        for epoch in range(1, epochs + 1):
            indices = rng.permutation(num_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]

            epoch_loss = 0.0
            num_batches = int(np.ceil(num_samples / batch_size))

            for b in range(num_batches):
                start = b * batch_size
                end = min(start + batch_size, num_samples)
                xb = X_shuffled[start:end]
                yb = y_shuffled[start:end]

                # Forward pass
                preds = self.forward(xb, training=True)
                batch_loss = loss_fn(preds, yb)
                epoch_loss += batch_loss * (end - start)

                # Backward pass
                loss_grad = loss_fn.backward()
                self.backward(loss_grad)

                # Optimizer step
                params, grads = self.get_params_and_grads()
                optimizer.step(params, grads)

            epoch_loss /= num_samples
            history["train_loss"].append(float(epoch_loss))

            # Train accuracy
            train_preds = self.forward(X_train, training=False)
            train_acc = self._compute_accuracy(train_preds, y_train)
            history["train_acc"].append(float(train_acc))

            # Validation metrics
            if val_data is not None:
                X_val, y_val = val_data
                val_preds = self.forward(X_val, training=False)
                val_loss = loss_fn(val_preds, y_val)
                val_acc = self._compute_accuracy(val_preds, y_val)
                history["val_loss"].append(float(val_loss))
                history["val_acc"].append(float(val_acc))

        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self.forward(X, training=False)
        if preds.ndim > 1 and preds.shape[-1] > 1:
            return np.argmax(preds, axis=-1)
        return (preds >= 0.5).astype(int).squeeze()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X, training=False)

    @staticmethod
    def _compute_accuracy(preds: np.ndarray, targets: np.ndarray) -> float:
        if preds.ndim > 1 and preds.shape[-1] > 1:
            pred_labels = np.argmax(preds, axis=-1)
            target_labels = targets if targets.ndim == 1 else np.argmax(targets, axis=-1)
            return float(np.mean(pred_labels == target_labels))
        bin_preds = (preds >= 0.5).astype(int).squeeze()
        return float(np.mean(bin_preds == targets.squeeze()))

