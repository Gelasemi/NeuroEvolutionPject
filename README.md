#cat > README.md <<'EOF'
# Projet 9 — Optimisation évolutionnaire des réseaux de neurones

## Présentation

Ce projet étudie l'utilisation des algorithmes évolutionnaires et
des méthodes d'optimisation par essaim pour optimiser un réseau
de neurones artificiels.

L'objectif est de comparer différentes stratégies d'optimisation
sur des problèmes de classification.

## Objectifs

- Optimiser les poids d'un perceptron multicouche.
- Optimiser automatiquement l'architecture d'un réseau neuronal.
- Comparer les performances des algorithmes.
- Étudier la convergence, la précision et le temps d'exécution.

## Architecture expérimentale

### Variante A — Optimisation des poids

Dataset : Iris.

Algorithmes :
- Differential Evolution (DE)
- Covariance Matrix Adaptation Evolution Strategy (CMA-ES)
- Adam (référence par gradient)

### Variante B — Recherche d'architecture

Dataset : classification financière synthétique.

Algorithmes :
- Algorithme génétique (GA)
- Particle Swarm Optimization (PSO)
- Random Search (référence)

## Technologies

- Python 3.11
- NumPy
- SciPy
- scikit-learn
- pandas
- CMA-ES
- Matplotlib

## Installation

```bash
python -m pip install -r requirements.txt