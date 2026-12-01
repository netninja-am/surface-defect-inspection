"""Learn XOR with a NumPy MLP, manual backpropagation and gradient checks."""

import json
from datetime import datetime, timezone

import numpy as np

from config import OUTPUT_DIR


def forward(inputs, parameters):
    hidden = np.tanh(inputs @ parameters["w1"] + parameters["b1"])
    logits = hidden @ parameters["w2"] + parameters["b2"]

    # Numerically stable sigmoid.
    probabilities = np.exp(-np.logaddexp(0, -logits))
    return hidden, logits, probabilities


def calculate_gradients(inputs, targets, parameters):
    hidden, _, probabilities = forward(inputs, parameters)

    d_logits = (probabilities - targets) / len(inputs)

    d_w2 = hidden.T @ d_logits
    d_b2 = d_logits.sum(axis=0, keepdims=True)

    d_hidden = (d_logits @ parameters["w2"].T) * (1 - hidden**2)

    return {
        "w1": inputs.T @ d_hidden,
        "b1": d_hidden.sum(axis=0, keepdims=True),
        "w2": d_w2,
        "b2": d_b2,
    }


def calculate_loss(inputs, targets, parameters):
    _, logits, _ = forward(inputs, parameters)
    return float(np.mean(np.logaddexp(0, logits) - targets * logits))


def check_gradients(inputs, targets, parameters):
    epsilon = 1e-5
    analytical = calculate_gradients(inputs, targets, parameters)
    results = {}

    for name, values in parameters.items():
        numerical = np.zeros_like(values)

        for index in np.ndindex(values.shape):
            original = float(values[index])

            try:
                values[index] = original + epsilon
                loss_plus = calculate_loss(inputs, targets, parameters)

                values[index] = original - epsilon
                loss_minus = calculate_loss(inputs, targets, parameters)
            finally:
                values[index] = original

            numerical[index] = (loss_plus - loss_minus) / (2 * epsilon)

        max_error = float(np.max(np.abs(analytical[name] - numerical)))

        passed = bool(
            np.allclose(
                analytical[name],
                numerical,
                atol=1e-7,
                rtol=1e-5,
            )
        )

        results[name] = {
            "parameter_count": int(values.size),
            "maximum_absolute_error": max_error,
            "passed": passed,
        }

        print(
            f"  {name}: max error={max_error:.3e} | " f"{'PASS' if passed else 'FAIL'}"
        )

        if not passed:
            raise AssertionError(f"Backpropagation gradient check failed for {name}")

    print(
        f"All {sum(item['parameter_count'] for item in results.values())} parameter gradients passed."
    )
    return results


def main():
    inputs = np.array(
        [[0, 0], [0, 1], [1, 0], [1, 1]],
        dtype=np.float64,
    )
    targets = np.array(
        [[0], [1], [1], [0]],
        dtype=np.float64,
    )

    rng = np.random.default_rng(42)

    # Architecture: 2 inputs → 4 hidden neurons → 1 output.
    parameters = {
        "w1": rng.normal(0, 1 / np.sqrt(2), size=(2, 4)),
        "b1": np.zeros((1, 4)),
        "w2": rng.normal(0, 0.5, size=(4, 1)),
        "b2": np.zeros((1, 1)),
    }

    gradient_check = check_gradients(
        inputs,
        targets,
        parameters,
    )

    learning_rate = 0.1
    training_steps = 10_000
    history = []

    for step in range(training_steps + 1):
        hidden, logits, probabilities = forward(inputs, parameters)

        # Binary cross-entropy computed directly from logits.
        loss = float(np.mean(np.logaddexp(0, logits) - targets * logits))

        if not np.isfinite(loss):
            raise RuntimeError("Training produced a non-finite loss.")

        predictions = (probabilities >= 0.5).astype(int)
        accuracy = float(np.mean(predictions == targets))

        if step % 1000 == 0:
            history.append(
                {
                    "step": step,
                    "loss": loss,
                    "accuracy": accuracy,
                }
            )
            print(f"Step {step:5d} | " f"Loss: {loss:.6f} | Accuracy: {accuracy:.1%}")

        # Evaluate after the final update without updating again.
        if step == training_steps:
            break

        gradients = calculate_gradients(
            inputs,
            targets,
            parameters,
        )

        for name in parameters:
            parameters[name] -= learning_rate * gradients[name]

    print("Targets:    ", targets.astype(int).ravel().tolist())
    print("Predictions:", predictions.ravel().tolist())

    assert np.array_equal(
        predictions, targets
    ), "The network did not learn all four XOR inputs."

    now = datetime.now(timezone.utc)
    run_dir = (
        OUTPUT_DIR / "experiments" / f"numpy_mlp_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "gradient_check": gradient_check,
        "experiment": "XOR with manual NumPy backpropagation",
        "created_at_utc": now.isoformat(),
        "architecture": [2, 4, 1],
        "hidden_activation": "tanh",
        "output_activation": "sigmoid",
        "loss_function": "binary_cross_entropy",
        "optimizer": "full_batch_gradient_descent",
        "seed": 42,
        "learning_rate": learning_rate,
        "training_steps": training_steps,
        "final_loss": loss,
        "accuracy": accuracy,
        "inputs": inputs.tolist(),
        "targets": targets.astype(int).ravel().tolist(),
        "predictions": predictions.ravel().tolist(),
        "scores": probabilities.ravel().tolist(),
        "history": history,
        "parameters": {name: value.tolist() for name, value in parameters.items()},
        "evaluation_scope": (
            "All four XOR truth-table inputs used for training. "
            "This demonstrates representational capacity and learning, "
            "not held-out generalization."
        ),
    }

    output_path = run_dir / "results.json"
    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
