import os
import json
import csv
import time
import statistics
from pathlib import Path

from src.data_loader import load_and_split_data, generate_finance_dataset
from src.variant_a_evo import run_variant_a
from src.variant_b_nas import run_variant_b


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"

# Paramètres configurables depuis Git Bash
N_RUNS = int(os.getenv("N_RUNS", "2"))
A_BUDGET = int(os.getenv("A_BUDGET", "36"))
B_BUDGET = int(os.getenv("B_BUDGET", "12"))

METHODS_A = ["de", "cmaes", "adam"]
METHODS_B = ["ga", "pso", "random"]


def json_default(value):
    """Convertit les types NumPy et les tuples pour le JSON."""
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    return str(value)


def execute_benchmarks():
    if N_RUNS < 1:
        raise ValueError("N_RUNS doit être supérieur ou égal à 1.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("PROJET 9 - BENCHMARK NEUROEVOLUTION")
    print("=" * 65)
    print(f"Répétitions : {N_RUNS}")
    print(f"Budget Variante A : {A_BUDGET}")
    print(f"Budget Variante B : {B_BUDGET}")
    print("Exécution séquentielle : un seul calcul à la fois.")

    # Les jeux de données et les découpages restent fixes
    # pour comparer les méthodes dans les mêmes conditions.
    generate_finance_dataset(seed=42)
    iris_data = load_and_split_data("iris", seed=42)
    finance_data = load_and_split_data("finance", seed=42)

    records = []
    histories = []

    experiments = [
        ("A", "iris", iris_data, METHODS_A, A_BUDGET),
        ("B", "finance", finance_data, METHODS_B, B_BUDGET),
    ]

    total = len(METHODS_A) * N_RUNS + len(METHODS_B) * N_RUNS
    completed = 0

    for variant, dataset_name, data, methods, budget in experiments:
        for method in methods:
            for run_index in range(N_RUNS):
                completed += 1
                seed = 100 + run_index

                print(
                    f"\n[{completed}/{total}] "
                    f"Variante {variant} | {dataset_name} | "
                    f"{method.upper()} | répétition {run_index + 1}/{N_RUNS}"
                )

                start = time.perf_counter()

                if variant == "A":
                    history, test_accuracy = run_variant_a(
                        data,
                        method=method,
                        max_evals=budget,
                        seed=seed,
                    )
                    best_params = None
                else:
                    history, test_accuracy, best_params = run_variant_b(
                        data,
                        method=method,
                        max_evals=budget,
                        seed=seed,
                    )

                elapsed = time.perf_counter() - start

                last = history[-1]
                record = {
                    "variant": variant,
                    "dataset": dataset_name,
                    "method": method,
                    "run": run_index + 1,
                    "seed": seed,
                    "budget": budget,
                    "evaluations": len(history),
                    "test_accuracy": float(test_accuracy),
                    "best_validation_loss": float(last["best_loss"]),
                    "accuracy_at_best_loss": float(last["best_accuracy"]),
                    "runtime_seconds": round(elapsed, 4),
                    "best_parameters": best_params,
                }

                records.append(record)
                histories.append({
                    "variant": variant,
                    "method": method,
                    "run": run_index + 1,
                    "history": history,
                })

                print(
                    f"  Évaluations : {len(history)}/{budget} | "
                    f"Test accuracy : {test_accuracy:.4f} | "
                    f"Durée : {elapsed:.2f} s"
                )

    # Résumé statistique par variante et méthode
    summary = []

    for variant in ["A", "B"]:
        for method in METHODS_A if variant == "A" else METHODS_B:
            group = [
                item for item in records
                if item["variant"] == variant and item["method"] == method
            ]

            accuracies = [item["test_accuracy"] for item in group]
            runtimes = [item["runtime_seconds"] for item in group]
            losses = [item["best_validation_loss"] for item in group]

            summary.append({
                "variant": variant,
                "method": method,
                "runs": len(group),
                "mean_test_accuracy": statistics.mean(accuracies),
                "std_test_accuracy": (
                    statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0
                ),
                "mean_validation_loss": statistics.mean(losses),
                "mean_runtime_seconds": statistics.mean(runtimes),
            })

    # Fichier JSON complet : résultats et historiques
    output = {
        "configuration": {
            "runs": N_RUNS,
            "variant_a_budget": A_BUDGET,
            "variant_b_budget": B_BUDGET,
            "execution": "sequential",
            "dataset_split_seed": 42,
        },
        "summary": summary,
        "records": records,
        "histories": histories,
    }

    json_path = RESULTS_DIR / "benchmark_results.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False, default=json_default)

    # Export CSV des résultats individuels
    csv_path = RESULTS_DIR / "benchmark_runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "variant", "dataset", "method", "run", "seed",
                "budget", "evaluations", "test_accuracy",
                "best_validation_loss", "accuracy_at_best_loss",
                "runtime_seconds", "best_parameters",
            ],
        )
        writer.writeheader()
        for item in records:
            row = item.copy()
            row["best_parameters"] = json.dumps(
                row["best_parameters"], ensure_ascii=False, default=json_default
            )
            writer.writerow(row)

    # Export CSV du résumé statistique
    summary_path = RESULTS_DIR / "benchmark_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print("\n" + "=" * 65)
    print("RÉSUMÉ DES RÉSULTATS")
    print("=" * 65)

    for item in summary:
        print(
            f"Variante {item['variant']} | {item['method'].upper()} : "
            f"accuracy = {item['mean_test_accuracy']:.4f} "
            f"+/- {item['std_test_accuracy']:.4f} | "
            f"durée moyenne = {item['mean_runtime_seconds']:.2f} s"
        )

    print("\nFichiers créés :")
    print(json_path)
    print(csv_path)
    print(summary_path)
    print("\nBenchmark terminé.")


if __name__ == "__main__":
    execute_benchmarks()
