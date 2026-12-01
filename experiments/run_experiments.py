"""Compare NumPy optimizers on XOR using identical initialization."""

import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from config import OUTPUT_DIR
from experiments.numpy_mlp import forward, calculate_gradients


def run_optimizer(name, settings, initial, inputs, targets, steps):
    parameters = {key: value.copy() for key, value in initial.items()}
    first = {key: np.zeros_like(value) for key, value in parameters.items()}
    second = {key: np.zeros_like(value) for key, value in parameters.items()}

    learning_rate = settings["learning_rate"]
    history = []
    first_loss_below_001 = None

    for step in range(steps + 1):
        _, logits, probabilities = forward(inputs, parameters)

        loss = float(np.mean(np.logaddexp(0, logits) - targets * logits))
        if not np.isfinite(loss):
            raise RuntimeError(f"{name}: non-finite loss at step {step}")

        predictions = (probabilities >= 0.5).astype(int)
        accuracy = float(np.mean(predictions == targets))

        if first_loss_below_001 is None and loss < 0.01:
            first_loss_below_001 = step

        if step % 100 == 0:
            history.append(
                {
                    "step": step,
                    "loss": loss,
                    "accuracy": accuracy,
                }
            )

        if step == steps:
            break

        gradients = calculate_gradients(inputs, targets, parameters)
        update_number = step + 1

        for key in parameters:
            gradient = gradients[key]

            if name == "GD":
                parameters[key] -= learning_rate * gradient

            elif name == "Momentum":
                momentum = settings["momentum"]

                first[key] = momentum * first[key] + gradient
                parameters[key] -= learning_rate * first[key]

            elif name == "Adam":
                beta1 = settings["beta1"]
                beta2 = settings["beta2"]
                epsilon = settings["epsilon"]

                first[key] = beta1 * first[key] + (1 - beta1) * gradient
                second[key] = beta2 * second[key] + (1 - beta2) * gradient**2

                corrected_first = first[key] / (1 - beta1**update_number)
                corrected_second = second[key] / (1 - beta2**update_number)

                parameters[key] -= (
                    learning_rate
                    * corrected_first
                    / (np.sqrt(corrected_second) + epsilon)
                )

            else:
                raise ValueError(f"Unknown optimizer: {name}")

    return {
        "settings": settings,
        "final_loss": loss,
        "final_accuracy": accuracy,
        "first_step_loss_below_0.01": first_loss_below_001,
        "predictions": predictions.ravel().tolist(),
        "scores": probabilities.ravel().tolist(),
        "history": history,
        "final_parameters": {key: value.tolist() for key, value in parameters.items()},
    }


def main():
    inputs = np.array(
        [[0, 0], [0, 1], [1, 0], [1, 1]],
        dtype=np.float64,
    )
    targets = np.array(
        [[0], [1], [1], [0]],
        dtype=np.float64,
    )

    # Fixed beforehand; do not discard seeds with poor results.
    seeds = [0, 1, 2, 3, 42]
    steps = 10_000

    configurations = {
        "GD": {"learning_rate": 0.1},
        "Momentum": {
            "learning_rate": 0.1,
            "momentum": 0.9,
        },
        "Adam": {
            "learning_rate": 0.01,
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-8,
        },
    }

    now = datetime.now(timezone.utc)
    run_dir = (
        OUTPUT_DIR
        / "experiments"
        / f"optimizers_multiseed_{now.strftime('%Y%m%d_%H%M%S_%f')}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    all_results = {name: [] for name in configurations}

    for seed in seeds:
        rng = np.random.default_rng(seed)

        initial = {
            "w1": rng.normal(0, 1 / np.sqrt(2), size=(2, 4)),
            "b1": np.zeros((1, 4)),
            "w2": rng.normal(0, 0.5, size=(4, 1)),
            "b2": np.zeros((1, 1)),
        }

        seed_results = {}

        for name, settings in configurations.items():
            # run_optimizer copies initial parameters for each run.
            result = run_optimizer(
                name,
                settings,
                initial,
                inputs,
                targets,
                steps,
            )
            result["seed"] = seed

            seed_results[name] = result
            all_results[name].append(result)

            print(
                f"Seed {seed} | {name:8s} | "
                f"Loss: {result['final_loss']:.8f} | "
                f"Accuracy: {result['final_accuracy']:.1%}",
                flush=True,
            )

        starting_losses = [
            result["history"][0]["loss"] for result in seed_results.values()
        ]

        assert len(set(starting_losses)) == 1, f"Initial losses differ for seed {seed}."

        # Save after each seed so completed runs are preserved.
        seed_report = {
            "seed": seed,
            "initial_parameters": {
                key: value.tolist() for key, value in initial.items()
            },
            "results": seed_results,
        }

        (run_dir / f"seed_{seed}.json").write_text(
            json.dumps(seed_report, indent=2),
            encoding="utf-8",
        )

    summaries = {}

    print("\nSUMMARY ACROSS FIVE SEEDS")

    for name, runs in all_results.items():
        losses = np.array([run["final_loss"] for run in runs])
        accuracies = np.array([run["final_accuracy"] for run in runs])
        threshold_steps = [
            run["first_step_loss_below_0.01"]
            for run in runs
            if run["first_step_loss_below_0.01"] is not None
        ]

        summary = {
            "settings": configurations[name],
            "number_of_runs": len(runs),
            "perfect_accuracy_runs": int(np.count_nonzero(accuracies == 1.0)),
            "mean_final_accuracy": float(accuracies.mean()),
            "mean_final_loss": float(losses.mean()),
            "sample_std_final_loss": float(losses.std(ddof=1)),
            "minimum_final_loss": float(losses.min()),
            "maximum_final_loss": float(losses.max()),
            "runs_reaching_loss_below_0.01": len(threshold_steps),
            "median_steps_below_0.01_among_reached": (
                float(np.median(threshold_steps)) if threshold_steps else None
            ),
        }
        summaries[name] = summary

        print(f"\n{name}")
        print("  Perfect XOR runs: " f"{summary['perfect_accuracy_runs']}/{len(seeds)}")
        print(
            f"  Final loss: {summary['mean_final_loss']:.8f} "
            f"+/- {summary['sample_std_final_loss']:.8f} "
            "(mean +/- sample SD)"
        )
        print("  Runs reaching loss < 0.01: " f"{len(threshold_steps)}/{len(seeds)}")
        print(
            "  Median steps among runs reaching threshold:",
            summary["median_steps_below_0.01_among_reached"],
        )

    report = {
        "experiment": "XOR optimizer comparison across five seeds",
        "created_at_utc": now.isoformat(),
        "seeds": seeds,
        "architecture": [2, 4, 1],
        "updates_per_run": steps,
        "batch_size": 4,
        "inputs": inputs.tolist(),
        "targets": targets.ravel().tolist(),
        "summary": summaries,
        "limitations": (
            "Five initializations on one four-example training problem. "
            "Learning rates differ across optimizer configurations. "
            "Shaded plot bands show minimum-to-maximum loss across "
            "seeds, not confidence intervals. Threshold-step medians "
            "exclude runs that never reached the threshold; their "
            "counts are reported separately. No held-out evaluation."
        ),
    }

    (run_dir / "summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    # Save a compact table that can be opened in Excel.
    import csv

    with (run_dir / "runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "optimizer",
                "seed",
                "learning_rate",
                "final_loss",
                "final_accuracy",
                "first_step_loss_below_0.01",
            ]
        )

        for name, runs in all_results.items():
            for run in runs:
                writer.writerow(
                    [
                        name,
                        run["seed"],
                        run["settings"]["learning_rate"],
                        run["final_loss"],
                        run["final_accuracy"],
                        run["first_step_loss_below_0.01"],
                    ]
                )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for name, runs in all_results.items():
        updates = [row["step"] for row in runs[0]["history"]]
        loss_curves = np.array(
            [[row["loss"] for row in run["history"]] for run in runs]
        )

        (line,) = axes[0].plot(
            updates,
            np.median(loss_curves, axis=0),
            label=(f"{name} " f"(lr={configurations[name]['learning_rate']})"),
        )

        axes[0].fill_between(
            updates,
            loss_curves.min(axis=0),
            loss_curves.max(axis=0),
            color=line.get_color(),
            alpha=0.15,
        )

    axes[0].set_title("Median loss; shading = min–max across seeds")
    axes[0].set_xlabel("Parameter updates")
    axes[0].set_ylabel("Binary cross-entropy — log scale")
    axes[0].set_yscale("log")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    positions = np.arange(len(configurations))
    offsets = np.linspace(-0.15, 0.15, len(seeds))

    for position, (name, runs) in zip(positions, all_results.items()):
        for offset, run in zip(offsets, runs):
            axes[1].scatter(
                position + offset,
                run["final_loss"],
                color=f"C{position}",
                s=40,
            )

    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(list(configurations))
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Final binary cross-entropy — log scale")
    axes[1].set_title("Final loss: each point is one seed")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("XOR optimizer comparison: five fixed initializations")
    fig.tight_layout()

    plot_path = run_dir / "optimizer_multiseed.png"
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Results folder: {run_dir}")
    print(f"Plot: {plot_path}")


if __name__ == "__main__":
    main()
