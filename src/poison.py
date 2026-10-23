import numpy as np
import pandas as pd

COLONNES_NOMBRES = ["age", "balance", "day_of_week", "duration",
                     "campaign", "pdays", "previous"]

def generate_poison(X, y, poison_type, poison_rate, random_seed=42):
    rng = np.random.default_rng(random_seed)
    n = len(y)
    is_poisoned = np.zeros(n, dtype=bool)

    X_poisoned = X.copy().reset_index(drop=True)
    y_poisoned = y.copy().reset_index(drop=True)

    if poison_type == "P1":
        n_poison = int(n * poison_rate)
        indices = rng.choice(n, size=n_poison, replace=False)
        y_poisoned.iloc[indices] = 1 - y_poisoned.iloc[indices]
        is_poisoned[indices] = True

    elif poison_type == "P2":
        candidats = np.where(y_poisoned == 1)[0]
        n_poison = min(int(n * poison_rate), len(candidats))
        indices = rng.choice(candidats, size=n_poison, replace=False)
        y_poisoned.iloc[indices] = 1 - y_poisoned.iloc[indices]
        is_poisoned[indices] = True

    elif poison_type == "P3":
        n_poison = int(n * poison_rate)
        indices = rng.choice(n, size=n_poison, replace=False)
        X_poisoned[COLONNES_NOMBRES] = X_poisoned[COLONNES_NOMBRES].astype(float)
        for col in COLONNES_NOMBRES:
            bruit = rng.normal(0, X_poisoned[col].std(), size=n_poison)
            X_poisoned.loc[indices, col] = X_poisoned.loc[indices, col] + bruit
        is_poisoned[indices] = True

    elif poison_type == "P4":
        n_poison = int(n * poison_rate)
        indices = rng.choice(n, size=n_poison, replace=True)

        X_dupliques = X_poisoned.iloc[indices].copy().reset_index(drop=True)
        y_dupliques = y_poisoned.iloc[indices].copy().reset_index(drop=True)
        X_dupliques[COLONNES_NOMBRES] = X_dupliques[COLONNES_NOMBRES].astype(float)

        for col in COLONNES_NOMBRES:
            bruit = rng.normal(0, X_dupliques[col].std(), size=n_poison)
            X_dupliques[col] = X_dupliques[col] + bruit

        X_poisoned = pd.concat([X_poisoned, X_dupliques], ignore_index=True)
        y_poisoned = pd.concat([y_poisoned, y_dupliques], ignore_index=True)
        is_poisoned = np.concatenate([is_poisoned, np.ones(n_poison, dtype=bool)])

    else:
        raise NotImplementedError(f"poison_type '{poison_type}' pas encore implémenté")

    return X_poisoned, y_poisoned, is_poisoned