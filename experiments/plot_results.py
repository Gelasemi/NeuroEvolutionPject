
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"

JSON_FILE = RESULTS_DIR / "benchmark_results.json"
SUMMARY_FILE = RESULTS_DIR / "benchmark_summary.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CHARGEMENT DES RESULTATS
# ============================================================

def load_results():
    """Charge les résultats du benchmark."""

    if not JSON_FILE.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {JSON_FILE}"
        )

    with open(JSON_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    histories = data.get("histories", [])

    if not histories:
        raise ValueError(
            "Aucun historique de convergence disponible."
        )

    return data


def load_summary():
    """Charge le résumé CSV des performances."""

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {SUMMARY_FILE}"
        )

    return pd.read_csv(SUMMARY_FILE)


# ============================================================
# GRAPHIQUE 1 : COMPARAISON DES ACCURACIES
# ============================================================

def plot_accuracy(summary, variant, filename):
    """Compare les accuracies moyennes avec écarts-types."""

    selected = summary[
        summary["variant"] == variant
    ].copy()

    if selected.empty:
        print(f"Aucune donnée pour la variante {variant}.")
        return

    selected = selected.sort_values("method")

    methods = selected["method"].str.upper()
    means = selected["mean_test_accuracy"].to_numpy()
    stds = selected["std_test_accuracy"].fillna(0).to_numpy()

    x = np.arange(len(methods))

    plt.figure(figsize=(9, 5))

    plt.bar(
        x,
        means,
        yerr=stds,
        capsize=5,
        alpha=0.85
    )

    plt.xticks(x, methods)
    plt.ylim(0, 1.05)

    plt.title(
        f"Comparaison des performances - Variante {variant}"
    )
    plt.xlabel("Algorithme")
    plt.ylabel("Accuracy moyenne sur le test")

    plt.grid(
        axis="y",
        alpha=0.25
    )

    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / filename,
        dpi=180
    )
    plt.close()

    print(f"Graphique créé : {filename}")


# ============================================================
# GRAPHIQUE 2 : CONVERGENCE
# MOYENNE ET ECART-TYPE
# ============================================================

def plot_convergence(histories, variant, filename):
    """
    Affiche la meilleure perte de validation cumulée.
    La courbe représente la moyenne des répétitions.
    La zone ombrée représente +/- un écart-type.
    """

    selected = [
        item
        for item in histories
        if item.get("variant") == variant
    ]

    if not selected:
        print(f"Aucun historique pour la variante {variant}.")
        return

    methods = sorted(
        set(item["method"] for item in selected)
    )

    plt.figure(figsize=(10, 6))

    for method in methods:

        curves = [
            [
                point["best_loss"]
                for point in item["history"]
            ]
            for item in selected
            if (
                item.get("method") == method
                and item.get("history")
            )
        ]

        if not curves:
            continue

        # Aligner les historiques sur leur longueur commune.
        common_length = min(
            len(curve)
            for curve in curves
        )

        matrix = np.array([
            curve[:common_length]
            for curve in curves
        ])

        mean_curve = np.mean(
            matrix,
            axis=0
        )

        if len(curves) > 1:
            std_curve = np.std(
                matrix,
                axis=0,
                ddof=1
            )
        else:
            std_curve = np.zeros(common_length)

        x = np.arange(
            1,
            common_length + 1
        )

        plt.plot(
            x,
            mean_curve,
            label=method.upper()
        )

        plt.fill_between(
            x,
            np.maximum(mean_curve - std_curve, 0),
            mean_curve + std_curve,
            alpha=0.15
        )

    plt.title(
        f"Convergence - Variante {variant}"
    )

    plt.xlabel("Nombre d'évaluations")
    plt.ylabel("Meilleure perte de validation")

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=180
    )

    plt.close()

    print(f"Graphique créé : {filename}")


# ============================================================
# GRAPHIQUE 3 : TEMPS D'EXECUTION
# ============================================================

def plot_runtime(summary, variant, filename):
    """Compare les temps moyens d'exécution."""

    selected = summary[
        summary["variant"] == variant
    ].copy()

    if selected.empty:
        print(f"Aucune donnée pour la variante {variant}.")
        return

    selected = selected.sort_values("method")

    methods = selected["method"].str.upper()
    runtimes = selected["mean_runtime_seconds"].to_numpy()

    x = np.arange(len(methods))

    plt.figure(figsize=(9, 5))

    plt.bar(
        x,
        runtimes,
        alpha=0.85
    )

    plt.xticks(x, methods)

    plt.title(
        f"Temps d'exécution - Variante {variant}"
    )

    plt.xlabel("Algorithme")
    plt.ylabel("Temps moyen (secondes)")

    plt.grid(
        axis="y",
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=180
    )

    plt.close()

    print(f"Graphique créé : {filename}")


# ============================================================
# GENERATION DES SIX GRAPHIQUES
# ============================================================

def main():

    print("=" * 65)
    print("GENERATION DES GRAPHIQUES DU BENCHMARK")
    print("=" * 65)

    data = load_results()
    summary = load_summary()

    histories = data["histories"]

    print(
        f"Nombre d'exécutions : {len(data.get('records', []))}"
    )

    print(
        f"Nombre d'historiques : {len(histories)}"
    )

    # ---------------- VARIANTE A ----------------

    print("\nVARIANTE A : OPTIMISATION DES POIDS")

    plot_accuracy(
        summary,
        "A",
        "variant_a_accuracy.png"
    )

    plot_convergence(
        histories,
        "A",
        "variant_a_convergence.png"
    )

    plot_runtime(
        summary,
        "A",
        "variant_a_runtime.png"
    )

    # ---------------- VARIANTE B ----------------

    print("\nVARIANTE B : OPTIMISATION DE L'ARCHITECTURE")

    plot_accuracy(
        summary,
        "B",
        "variant_b_accuracy.png"
    )

    plot_convergence(
        histories,
        "B",
        "variant_b_convergence.png"
    )

    plot_runtime(
        summary,
        "B",
        "variant_b_runtime.png"
    )

    print("\n" + "=" * 65)
    print("GENERATION TERMINEE AVEC SUCCES")
    print("=" * 65)

    print("\nGraphiques disponibles dans :")
    print(RESULTS_DIR)


# ============================================================
# POINT D'ENTREE
# ============================================================

if __name__ == "__main__":
    main()
