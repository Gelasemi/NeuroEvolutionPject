import numpy as np


class BudgetExceededError(RuntimeError):
    """Exception levée lorsque le budget d'évaluations est épuisé."""
    pass


class BudgetTracker:
    """
    Suit les évaluations d'un algorithme d'optimisation.

    Objectif principal : minimiser la validation loss.
    Objectif secondaire : suivre la validation accuracy.
    """

    def __init__(self, max_evals=500):
        if not isinstance(max_evals, int) or max_evals < 1:
            raise ValueError("max_evals doit être un entier positif.")

        self.max_evals = max_evals
        self.eval_count = 0

        self.best_loss = float("inf")
        self.best_val_acc = 0.0
        self.best_solution = None
        self.best_accuracy_seen = 0.0

        self.history = []

    def require_capacity(self):
        """Vérifie le budget avant un calcul coûteux."""
        if self.eval_count >= self.max_evals:
            raise BudgetExceededError(
                f"Budget épuisé : {self.eval_count}/{self.max_evals}"
            )

    def record(self, loss, val_acc, solution=None):
        """Enregistre une évaluation et détecte une amélioration."""
        self.require_capacity()

        loss = float(loss)
        val_acc = float(val_acc)

        if not np.isfinite(loss):
            raise ValueError("La validation loss doit être finie.")

        if not np.isfinite(val_acc) or not 0.0 <= val_acc <= 1.0:
            raise ValueError(
                "La validation accuracy doit être comprise entre 0 et 1."
            )

        self.eval_count += 1
        self.best_accuracy_seen = max(self.best_accuracy_seen, val_acc)

        improved = loss < self.best_loss

        if improved:
            self.best_loss = loss
            self.best_val_acc = val_acc

            if solution is not None:
                self.best_solution = np.asarray(solution).copy()

        self.history.append({
            "evaluation": self.eval_count,
            "loss": loss,
            "accuracy": val_acc,
            "best_loss": self.best_loss,
            "best_accuracy": self.best_val_acc,
        })

        return improved

    def summary(self):
        """Retourne un résumé des performances."""
        return {
            "evaluations": self.eval_count,
            "budget": self.max_evals,
            "best_validation_loss": self.best_loss,
            "accuracy_at_best_loss": self.best_val_acc,
            "best_accuracy_seen": self.best_accuracy_seen,
        }
