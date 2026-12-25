# Projet 9 — Optimisation évolutionnaire des réseaux de neurones

**Comparaison des algorithmes évolutionnaires, des stratégies d'évolution et des méthodes d'optimisation classiques pour la classification.**

## 1. Présentation du projet

Ce projet étudie l'optimisation d'un perceptron multicouche (MLP) à l'aide de méthodes inspirées de l'évolution biologique et de l'intelligence collective.

Deux problèmes complémentaires sont étudiés :

- **Variante A :** optimisation des poids du réseau neuronal.
- **Variante B :** optimisation de l'architecture et des hyperparamètres du réseau.

L'objectif est de comparer les performances prédictives, la convergence et le coût d'exécution des différentes méthodes.

## 2. Objectifs scientifiques

- Étudier l'optimisation des poids d'un réseau neuronal par des stratégies évolutionnaires.
- Comparer Differential Evolution, CMA-ES et Adam.
- Étudier la recherche automatique d'architectures neuronales.
- Comparer un algorithme génétique, PSO et Random Search.
- Mesurer la précision, la perte de validation, la stabilité et le temps d'exécution.
- Analyser les avantages et les limites de chaque approche.

## 3. Architecture expérimentale

### Variante A — Optimisation des poids

**Jeu de données : Iris**

Le réseau neuronal est un perceptron multicouche implémenté en NumPy.

Méthodes comparées :

| Méthode | Description |
|---|---|
| DE | Differential Evolution |
| CMA-ES | Covariance Matrix Adaptation Evolution Strategy |
| Adam | Référence utilisant l'optimisation par gradient |

Configuration expérimentale :
- 3 répétitions par méthode.
- Budget de 36 évaluations par répétition.
- Même découpage des données pour les méthodes comparées.
- Sélection du meilleur candidat à partir de la perte de validation.

### Variante B — Optimisation de l'architecture

**Jeu de données : classification financière synthétique**

Le dataset est généré avec `sklearn.datasets.make_classification`.

Caractéristiques :
- 1 500 observations.
- 12 variables explicatives.
- Classification binaire.
- Distribution de classes configurée à 80 % / 20 %.
- Bruit de classification configuré à 3 %.

Méthodes comparées :

| Méthode | Description |
|---|---|
| GA | Algorithme génétique |
| PSO | Particle Swarm Optimization |
| Random Search | Recherche aléatoire de référence |

Les paramètres recherchés comprennent :
- Le nombre de couches cachées.
- Le nombre de neurones par couche.
- La fonction d'activation.
- Le taux d'apprentissage.
- Le paramètre de régularisation alpha.

Configuration expérimentale :
- 3 répétitions par méthode.
- Budget de 30 évaluations par répétition.
- Sélection des configurations à partir de la perte de validation.

## 4. Préparation des données

Les deux datasets utilisent une séparation stratifiée :

| Ensemble | Proportion |
|---|---:|
| Entraînement | 60 % |
| Validation | 20 % |
| Test | 20 % |

La normalisation StandardScaler est ajustée uniquement sur les données d'entraînement.

Les transformations calculées sur l'entraînement sont ensuite appliquées aux ensembles de validation et de test.

Cette méthode limite le risque de fuite de données.

Le jeu de test est réservé à l'évaluation finale.

## 5. Indicateurs d'évaluation

Les méthodes sont évaluées selon plusieurs critères :

- **Test accuracy :** proportion de prédictions correctes sur le jeu de test.
- **Validation loss :** perte utilisée pour sélectionner les meilleurs candidats.
- **Convergence :** évolution de la meilleure perte de validation au fil des évaluations.
- **Runtime :** durée d'exécution de chaque expérience.
- **Stabilité :** dispersion des performances entre les répétitions.

Les résultats statistiques présentent la moyenne et l'écart-type des trois répétitions.

## 6. Résultats expérimentaux

### Variante A — Iris

| Méthode | Accuracy moyenne | Écart-type |
|---|---:|---:|
| DE | 48,89 % | 6,94 % |
| CMA-ES | 65,56 % | 23,65 % |
| Adam | 52,22 % | 29,12 % |

CMA-ES obtient la meilleure accuracy moyenne dans les expériences réalisées. Sa dispersion est cependant importante.

### Variante B — Finance synthétique

| Méthode | Accuracy moyenne | Écart-type |
|---|---:|---:|
| GA | 92,00 % | 0,33 % |
| PSO | 91,78 % | 0,19 % |
| Random Search | 91,44 % | 1,17 % |

Le GA obtient la meilleure accuracy moyenne, suivi de près par PSO et Random Search.

Les écarts sont faibles et ne permettent pas d'affirmer une supériorité statistique avec seulement trois répétitions.

### Interprétation

Les résultats suggèrent que les méthodes évolutionnaires peuvent rechercher efficacement des solutions dans des espaces de paramètres complexes.

Cependant, les performances dépendent du problème, du budget d'évaluation, de la représentation des solutions et des paramètres des algorithmes.

Les temps d'exécution doivent être interprétés avec prudence : une évaluation d'un candidat par DE ou CMA-ES ne représente pas nécessairement le même coût de calcul qu'une époque d'entraînement d'Adam ou qu'un entraînement de MLP pour la variante B.

## 7. Architecture du dépôt

```text
NeuroEvolutionPject/
│
├── data/
│   ├── iris.csv
│   └── finance_synthetic.csv
│
├── experiments/
│   ├── run_benchmark.py
│   └── plot_results.py
│
├── notebooks/
│
├── results/
│   ├── benchmark_results.json
│   ├── benchmark_runs.csv
│   ├── benchmark_summary.csv
│   ├── benchmark_summary_by_dataset.csv
│   ├── variant_a_accuracy.png
│   ├── variant_a_convergence.png
│   ├── variant_a_runtime.png
│   ├── variant_b_accuracy.png
│   ├── variant_b_convergence.png
│   └── variant_b_runtime.png
│
├── src/
│   ├── data_loader.py
│   ├── evaluator.py
│   ├── mlp_numpy.py
│   ├── variant_a_evo.py
│   └── variant_b_nas.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 8. Technologies utilisées

- Python 3.11
- NumPy
- SciPy
- scikit-learn
- pandas
- CMA-ES
- Matplotlib
- joblib

## 9. Installation

Créer un environnement virtuel :

```bash
python -m venv .venv
```

Activer l'environnement sous Windows Git Bash :

```bash
source .venv/Scripts/activate
```

Installer les dépendances :

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 10. Exécution

Lancer les expériences :

```bash
python -m experiments.run_benchmark
```

Configuration personnalisée :

```bash
N_RUNS=3 A_BUDGET=36 B_BUDGET=30 python -m experiments.run_benchmark
```

Générer les graphiques :

```bash
python -m experiments.plot_results
```

## 11. Fichiers de résultats

| Fichier | Contenu |
|---|---|
| benchmark_results.json | Résultats détaillés et historiques |
| benchmark_runs.csv | Résultats individuels |
| benchmark_summary.csv | Résumé par variante et méthode |
| benchmark_summary_by_dataset.csv | Résumé par dataset, variante et méthode |
| variant_a_accuracy.png | Comparaison des accuracies de A |
| variant_a_convergence.png | Convergence de A |
| variant_a_runtime.png | Temps d'exécution de A |
| variant_b_accuracy.png | Comparaison des accuracies de B |
| variant_b_convergence.png | Convergence de B |
| variant_b_runtime.png | Temps d'exécution de B |

## 12. Limites et perspectives

Les résultats présentés constituent une première étude expérimentale.

Les principales limites sont :

- Seulement trois répétitions par méthode.
- Un seul découpage train/validation/test par dataset.
- Un budget de recherche limité.
- Des coûts de calcul différents selon les méthodes.
- Un dataset financier synthétique qui ne représente pas nécessairement des données réelles.

Les perspectives d'amélioration comprennent :

- Augmenter le nombre de répétitions.
- Utiliser plusieurs découpages stratifiés ou une validation croisée adaptée.
- Étudier l'influence des budgets d'évaluation.
- Comparer les méthodes sur plusieurs datasets.
- Ajouter des indicateurs adaptés aux classes déséquilibrées : précision, rappel, F1-score et ROC-AUC.
- Étudier la robustesse et la reproductibilité des résultats.

## 13. Reproductibilité

La configuration du benchmark actuel est enregistrée dans `results/benchmark_results.json`.

Paramètres principaux :

- Nombre de répétitions : 3.
- Budget A : 36 évaluations.
- Budget B : 30 évaluations.
- Graine de découpage : 42.
- Exécution séquentielle.
- Graines des répétitions : 100, 101 et 102.

## 14. Conclusion

Cette étude a permis de comparer plusieurs approches d'optimisation appliquées aux réseaux de neurones artificiels.

Pour la variante A, consacrée à l'optimisation des poids sur Iris, CMA-ES obtient la meilleure précision moyenne observée (65,56 %). Cette performance reste toutefois accompagnée d'une variabilité importante entre les répétitions.

Pour la variante B, consacrée à l'optimisation de l'architecture et des hyperparamètres sur le jeu financier synthétique, l'algorithme génétique obtient la meilleure précision moyenne (92,00 %), suivi de très près par PSO (91,78 %) et Random Search (91,44 %).

Ces résultats montrent que les méthodes évolutionnaires et les méthodes d'intelligence collective constituent des approches intéressantes pour rechercher des configurations performantes de réseaux de neurones. Toutefois, trois répétitions et un seul découpage des données ne suffisent pas à établir une supériorité statistique générale.

Des expériences complémentaires, reposant sur davantage de répétitions, plusieurs découpages indépendants et une validation croisée, permettront de confirmer la stabilité et la généralisation des résultats.

## 15. Auteur

**Gelase**

Projet académique — Projet 9 : Optimisation des poids et hyperparamètres d'un réseau de neurones.
