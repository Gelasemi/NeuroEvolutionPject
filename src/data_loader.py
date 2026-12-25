import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def generate_finance_dataset(n_samples=1500, seed=42):
    """Génère un dataset financier synthétique (défaut de crédit, 20% de défauts)."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=12,
        n_informative=8,
        n_redundant=2,
        n_clusters_per_class=2,
        weights=[0.80, 0.20],
        flip_y=0.03,
        random_state=seed,
    )
    columns = [
        "revenu_mensuel", "ratio_dette", "age_compte", "nb_retards",
        "utilisation_credit", "montant_demande", "duree_pret", "epargne",
        "score_externe", "nb_produits", "anciennete_emploi", "var_macro"
    ]
    df = pd.DataFrame(X, columns=columns)
    df["defaut_paiement"] = y
    os.makedirs(DATA_DIR, exist_ok=True)
    csv_path = os.path.join(DATA_DIR, "finance_synthetic.csv")
    df.to_csv(csv_path, index=False)
    return X, y


def load_and_split_data(dataset_name="iris", seed=42):
    """Charge Iris ou Finance et retourne un découpage fixe Train/Val/Test (60/20/20)."""
    if dataset_name == "iris":
        data = load_iris()
        X, y = data.data, data.target
    elif dataset_name == "finance":
        csv_path = os.path.join(DATA_DIR, "finance_synthetic.csv")
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            X = df.drop(columns=["defaut_paiement"]).values
            y = df["defaut_paiement"].values
        else:
            X, y = generate_finance_dataset(seed=seed)
    else:
        raise ValueError("dataset_name doit être 'iris' ou 'finance'")

    # Split 60% Train, 40% Temp (Val + Test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=seed
    )
    # Split 20% Val, 20% Test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    # Normalisation ajustée uniquement sur Train (évite la fuite de données)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "n_features": X.shape[1],
        "n_classes": len(np.unique(y))
    }


if __name__ == "__main__":
    generate_finance_dataset()
    print("Datasets Iris et Finance prêts dans /data.")
