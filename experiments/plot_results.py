import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
JSON_PATH = RESULTS_DIR / "benchmark_results.json"


def load_results():
    if not JSON_PATH.exists():
        raise FileNotFoundError(
            "Résultats absents. Lance d'abord : "
            "python -m experiments.run_benchmark"
        )

    with JSON_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def plot_comparison(summary, variant, metric, title, ylabel, filename):
    selected = [item for item in summary if item["variant"] == variant]

    methods = [item["method"].upper() for item in selected]

    if metric == "accuracy":
        values = [item["mean_test_accuracy"] for item in selected]
        errors = [item["std_test_accuracy"] for item in selected]
    else:
        values = [item["mean_runtime_seconds"] for item in selected]
        errors = [0.0] * len(selected)

    plt.figure(figsize=(8, 5))
    plt.bar(methods, values, yerr=errors, capsize=5)
    plt.title(title)
    plt.xlabel("Méthode")
    plt.ylabel(ylabel)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=160)
    plt.close()


def plot_convergence(histories, variant, filename):
    selected = [
        item for item in histories
        if item["variant"] == variant
    ]

    methods = sorted(set(item["method"] for item in selected))

    plt.figure(figsize=(9, 5))

    for method in methods:
        curves = [
            [point["best_loss"] for point in item["history"]]
            for item in selected
            if item["method"] == method
        ]

        if not curves:
            continue

        # Aligne les répétitions sur leur longueur commune.
        common_length = min(len(curve) for curve in curves)
        matrix = np.array([curve[:common_length] for curve in curves])
        mean_curve = np.mean(matrix, axis=0)

        plt.plot(
            np.arange(1, common_length + 1),
            mean_curve,
            label=method.upper(),
        )

    plt.title(f"Convergence - Variante {variant}")
    plt.xlabel("Nombre d'évaluations")
    plt.ylabel("Meilleure validation loss")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=160)
    plt.close()


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_results()

    summary = data["summary"]
    histories = data["histories"]

    plot_comparison(
        summary, "A", "accuracy",
        "Variante A - précision sur le jeu de test",
        "Test accuracy",
        "variant_a_accuracy.png",
    )
    plot_comparison(
        summary, "B", "accuracy",
        "Variante B - précision sur le jeu de test",
        "Test accuracy",
        "variant_b_accuracy.png",
    )
    plot_comparison(
        summary, "A", "runtime",
        "Variante A - temps moyen d'exécution",
        "Temps (secondes)",
        "variant_a_runtime.png",
    )
    plot_comparison(
        summary, "B", "runtime",
        "Variante B - temps moyen d'exécution",
        "Temps (secondes)",
        "variant_b_runtime.png",
    )
    plot_convergence(histories, "A", "variant_a_convergence.png")
    plot_convergence(histories, "B", "variant_b_convergence.png")

    print("Graphiques créés dans :", RESULTS_DIR)
    for path in sorted(RESULTS_DIR.glob("*.png")):
        print(" -", path.name)


if __name__ == "__main__":
    main()
