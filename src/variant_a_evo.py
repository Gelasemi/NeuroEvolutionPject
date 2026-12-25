import copy
import numpy as np
import cma

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, log_loss

from src.mlp_numpy import NumpyMLP
from src.evaluator import BudgetTracker, BudgetExceededError


def run_variant_a(data, method="de", max_evals=500, seed=0):
    """
    Variante A : optimisation des poids d'un MLP.

    Méthodes :
        de    : Differential Evolution
        cmaes : Covariance Matrix Adaptation Evolution Strategy
        adam  : Optimisation par gradient (référence)

    Chaque évaluation correspond à une mesure sur le jeu de validation.
    Le jeu de test est réservé à l'évaluation finale.
    """

    if method not in ("de", "cmaes", "adam"):
        raise ValueError("method doit être 'de', 'cmaes' ou 'adam'.")

    if max_evals < 1:
        raise ValueError("max_evals doit être positif.")

    rng = np.random.default_rng(seed)

    hidden_size = 8
    layer_sizes = [
        data["n_features"],
        hidden_size,
        data["n_classes"],
    ]

    mlp = NumpyMLP(layer_sizes)
    tracker = BudgetTracker(max_evals=max_evals)

    lower_bound = -3.0
    upper_bound = 3.0

    best_model = None

    def evaluate_weights(weights):
        """Évalue un vecteur de poids sur validation."""
        tracker.require_capacity()

        val_loss, val_acc = mlp.evaluate(
            data["X_val"],
            data["y_val"],
            weights,
        )

        tracker.record(val_loss, val_acc, weights)

        return val_loss

    try:
        # --------------------------------------------------
        # 1. DIFFERENTIAL EVOLUTION
        # --------------------------------------------------
        if method == "de":

            dimension = mlp.num_params
            population_size = min(12, max_evals)

            population = rng.uniform(
                lower_bound,
                upper_bound,
                size=(population_size, dimension),
            )

            fitness = np.array([
                evaluate_weights(individual)
                for individual in population
            ])

            mutation_factor = 0.7
            crossover_rate = 0.8

            while tracker.max_evals - tracker.eval_count >= population_size:

                new_population = population.copy()
                new_fitness = fitness.copy()

                for i in range(population_size):

                    candidates = np.delete(
                        np.arange(population_size),
                        i,
                    )

                    a, b, c = rng.choice(
                        candidates,
                        size=3,
                        replace=False,
                    )

                    mutant = (
                        population[a]
                        + mutation_factor
                        * (population[b] - population[c])
                    )

                    mutant = np.clip(
                        mutant,
                        lower_bound,
                        upper_bound,
                    )

                    mask = rng.random(dimension) < crossover_rate
                    mask[rng.integers(dimension)] = True

                    trial = np.where(
                        mask,
                        mutant,
                        population[i],
                    )

                    trial_fitness = evaluate_weights(trial)

                    if trial_fitness <= fitness[i]:
                        new_population[i] = trial
                        new_fitness[i] = trial_fitness

                population = new_population
                fitness = new_fitness

        # --------------------------------------------------
        # 2. CMA-ES
        # --------------------------------------------------
        elif method == "cmaes":

            dimension = mlp.num_params
            population_size = min(12, max_evals)

            x0 = rng.normal(
                0.0,
                0.5,
                size=dimension,
            )

            options = {
                "seed": seed,
                "verbose": -9,
                "popsize": population_size,
                "bounds": [
                    [lower_bound] * dimension,
                    [upper_bound] * dimension,
                ],
            }

            es = cma.CMAEvolutionStrategy(
                x0,
                0.5,
                options,
            )

            while (
                not es.stop()
                and tracker.max_evals - tracker.eval_count >= population_size
            ):

                solutions = es.ask()

                fitnesses = [
                    evaluate_weights(solution)
                    for solution in solutions
                ]

                es.tell(solutions, fitnesses)

        # --------------------------------------------------
        # 3. ADAM : BASELINE PAR GRADIENT
        # --------------------------------------------------
        elif method == "adam":

            clf = MLPClassifier(
                hidden_layer_sizes=(hidden_size,),
                activation="tanh",
                solver="adam",
                max_iter=1,
                warm_start=True,
                random_state=seed,
            )

            classes = np.unique(data["y_train"])

            best_model = None

            while tracker.eval_count < tracker.max_evals:

                tracker.require_capacity()

                clf.partial_fit(
                    data["X_train"],
                    data["y_train"],
                    classes=classes,
                )

                val_probs = clf.predict_proba(data["X_val"])

                val_loss = log_loss(
                    data["y_val"],
                    val_probs,
                    labels=classes,
                )

                val_predictions = clf.predict(data["X_val"])

                val_acc = accuracy_score(
                    data["y_val"],
                    val_predictions,
                )

                improved = tracker.record(
                    val_loss,
                    val_acc,
                )

                if improved:
                    best_model = copy.deepcopy(clf)

    except BudgetExceededError:
        # Arrêt de sécurité si le budget est épuisé.
        pass

    # ------------------------------------------------------
    # 4. ÉVALUATION FINALE SUR TEST
    # ------------------------------------------------------

    if method in ("de", "cmaes"):

        if tracker.best_solution is None:
            raise RuntimeError(
                "Aucune solution valide n'a été évaluée."
            )

        _, test_acc = mlp.evaluate(
            data["X_test"],
            data["y_test"],
            tracker.best_solution,
        )

    else:

        if best_model is None:
            raise RuntimeError(
                "Adam n'a produit aucun modèle valide."
            )

        test_predictions = best_model.predict(data["X_test"])

        test_acc = accuracy_score(
            data["y_test"],
            test_predictions,
        )

    return tracker.history, float(test_acc)
