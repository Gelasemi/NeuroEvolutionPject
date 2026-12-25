import warnings
import numpy as np

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, log_loss

from src.evaluator import BudgetTracker, BudgetExceededError

warnings.filterwarnings("ignore", category=UserWarning)

# Espace de recherche :
# [nombre_couches, neurones_1, neurones_2, neurones_3,
#  log10(taux_apprentissage), activation, log10(alpha)]

ACTIVATIONS = ["relu", "tanh", "logistic"]

BOUNDS_LOW = np.array([
    1, 8, 8, 8, -4.0, 0, -5.0
], dtype=float)

BOUNDS_HIGH = np.array([
    3, 64, 64, 64, -1.0, 2, -1.0
], dtype=float)


def repair_and_decode(vec):
    """Convertit un vecteur de recherche en hyperparamètres valides."""

    vec = np.asarray(vec, dtype=float)

    if vec.shape != (7,):
        raise ValueError("Le vecteur doit contenir exactement 7 paramètres.")

    v = np.clip(vec, BOUNDS_LOW, BOUNDS_HIGH)

    n_layers = int(np.clip(np.round(v[0]), 1, 3))

    units = [
        int(np.clip(np.round(v[i]), 8, 64))
        for i in range(1, 4)
    ]

    hidden_layers = tuple(units[:n_layers])

    activation_index = int(np.clip(np.round(v[5]), 0, 2))

    params = {
        "hidden_layer_sizes": hidden_layers,
        "learning_rate_init": float(10 ** v[4]),
        "activation": ACTIVATIONS[activation_index],
        "alpha": float(10 ** v[6]),
    }

    return v, params


def run_variant_b(data, method="ga", max_evals=80, seed=0):
    """
    Variante B : recherche de l'architecture optimale.

    Méthodes :
        ga     : algorithme génétique
        pso    : essaim particulaire
        random : recherche aléatoire

    Objectif : minimiser la validation loss.

    Le jeu de test est utilisé uniquement après la sélection
    de la meilleure architecture.
    """

    if method not in ("ga", "pso", "random"):
        raise ValueError("method doit être 'ga', 'pso' ou 'random'.")

    if not isinstance(max_evals, int) or max_evals < 1:
        raise ValueError("max_evals doit être un entier positif.")

    rng = np.random.default_rng(seed)
    tracker = BudgetTracker(max_evals=max_evals)

    classes = np.unique(data["y_train"])

    def evaluate_architecture(vec):
        """Entraîne et évalue une architecture sur validation."""

        tracker.require_capacity()

        repaired_vec, params = repair_and_decode(vec)

        clf = MLPClassifier(
            **params,
            solver="adam",
            max_iter=80,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10,
            random_state=seed,
        )

        clf.fit(data["X_train"], data["y_train"])

        probabilities = clf.predict_proba(data["X_val"])

        val_loss = log_loss(
            data["y_val"],
            probabilities,
            labels=clf.classes_,
        )

        predictions = clf.predict(data["X_val"])

        val_acc = accuracy_score(
            data["y_val"],
            predictions,
        )

        tracker.record(
            val_loss,
            val_acc,
            repaired_vec,
        )

        return val_loss

    # --------------------------------------------------
    # 1. RANDOM SEARCH
    # --------------------------------------------------
    if method == "random":

        while tracker.eval_count < tracker.max_evals:

            candidate = rng.uniform(
                BOUNDS_LOW,
                BOUNDS_HIGH,
            )

            evaluate_architecture(candidate)

    # --------------------------------------------------
    # 2. GENETIC ALGORITHM
    # --------------------------------------------------
    elif method == "ga":

        population_size = min(6, max_evals)

        population = rng.uniform(
            BOUNDS_LOW,
            BOUNDS_HIGH,
            size=(population_size, 7),
        )

        fitness = np.array([
            evaluate_architecture(individual)
            for individual in population
        ])

        while tracker.max_evals - tracker.eval_count >= population_size:

            # Élitisme : conserver les deux meilleurs individus.
            elite_count = min(2, population_size)

            elite_indices = np.argsort(fitness)[:elite_count]

            new_population = [
                population[index].copy()
                for index in elite_indices
            ]

            while len(new_population) < population_size:

                # Sélection par tournoi.
                def tournament():
                    candidates = rng.choice(
                        population_size,
                        size=2,
                        replace=False,
                    )

                    winner = candidates[
                        np.argmin(fitness[candidates])
                    ]

                    return population[winner].copy()

                parent1 = tournament()
                parent2 = tournament()

                # Croisement uniforme.
                mask = rng.random(7) < 0.5

                child = np.where(
                    mask,
                    parent1,
                    parent2,
                )

                # Mutation gaussienne.
                if rng.random() < 0.8:
                    noise = rng.normal(
                        0,
                        0.10,
                        size=7,
                    ) * (BOUNDS_HIGH - BOUNDS_LOW)

                    child += noise

                child, _ = repair_and_decode(child)

                new_population.append(child)

            population = np.asarray(new_population)

            fitness = np.array([
                evaluate_architecture(individual)
                for individual in population
            ])

    # --------------------------------------------------
    # 3. PARTICLE SWARM OPTIMIZATION
    # --------------------------------------------------
    elif method == "pso":

        n_particles = min(6, max_evals)

        positions = rng.uniform(
            BOUNDS_LOW,
            BOUNDS_HIGH,
            size=(n_particles, 7),
        )

        velocities = np.zeros_like(positions)

        personal_best_positions = positions.copy()

        personal_best_losses = np.array([
            evaluate_architecture(position)
            for position in positions
        ])

        global_best_index = np.argmin(personal_best_losses)

        global_best_position = (
            personal_best_positions[global_best_index].copy()
        )

        global_best_loss = personal_best_losses[global_best_index]

        inertia = 0.6
        cognitive = 1.5
        social = 1.5

        while tracker.max_evals - tracker.eval_count >= n_particles:

            r1 = rng.random((n_particles, 7))
            r2 = rng.random((n_particles, 7))

            velocities = (
                inertia * velocities
                + cognitive * r1
                * (personal_best_positions - positions)
                + social * r2
                * (global_best_position - positions)
            )

            positions = np.clip(
                positions + velocities,
                BOUNDS_LOW,
                BOUNDS_HIGH,
            )

            for i in range(n_particles):

                loss = evaluate_architecture(positions[i])

                if loss < personal_best_losses[i]:

                    personal_best_losses[i] = loss

                    personal_best_positions[i] = (
                        positions[i].copy()
                    )

                    if loss < global_best_loss:

                        global_best_loss = loss

                        global_best_position = (
                            positions[i].copy()
                        )

    # --------------------------------------------------
    # 4. RÉENTRAÎNEMENT FINAL
    # --------------------------------------------------

    if tracker.best_solution is None:
        raise RuntimeError("Aucune architecture valide trouvée.")

    _, best_params = repair_and_decode(
        tracker.best_solution
    )

    X_train_val = np.concatenate(
        [data["X_train"], data["X_val"]],
        axis=0,
    )

    y_train_val = np.concatenate(
        [data["y_train"], data["y_val"]],
        axis=0,
    )

    final_model = MLPClassifier(
        **best_params,
        solver="adam",
        max_iter=120,
        random_state=seed,
    )

    final_model.fit(
        X_train_val,
        y_train_val,
    )

    test_predictions = final_model.predict(data["X_test"])

    test_acc = accuracy_score(
        data["y_test"],
        test_predictions,
    )

    return tracker.history, float(test_acc), best_params
