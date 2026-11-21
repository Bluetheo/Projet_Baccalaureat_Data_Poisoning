import numpy as np
import pandas as pd
COLONNES_NOMBRES = ["age", "balance", "day_of_week", "duration", "campaign", "pdays", "previous"]
COLONNES_TEXTE = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
N_COLONNES_CORROMPUES = 3   # P3_cat : nombre de colonnes catégorielles modifiées par ligne empoisonnée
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
    elif poison_type == "P3_cat":
        # Variante catégorielle de P3 : dans chaque ligne choisie, N_COLONNES_CORROMPUES colonnes
        # catégorielles reçoivent une autre modalité DÉJÀ existante dans la colonne (valeur plausible).
        n_poison = int(n * poison_rate)
        indices = rng.choice(n, size=n_poison, replace=False)
        choix = np.array([rng.choice(len(COLONNES_TEXTE), size=N_COLONNES_CORROMPUES, replace=False)
                          for _ in range(n_poison)]).reshape(n_poison, N_COLONNES_CORROMPUES)
        for j, col in enumerate(COLONNES_TEXTE):
            lignes = indices[(choix == j).any(axis=1)]
            modalites = np.array(sorted(X_poisoned[col].dropna().unique()))
            if len(lignes) == 0 or len(modalites) < 2:
                continue
            position = pd.Index(modalites).get_indexer(X_poisoned.loc[lignes, col])   # -1 si valeur manquante
            decalage = rng.integers(1, len(modalites), size=len(lignes))               # garantit une modalité différente
            hasard = rng.integers(0, len(modalites), size=len(lignes))
            nouvelle = np.where(position >= 0, (position + decalage) % len(modalites), hasard)
            X_poisoned.loc[lignes, col] = modalites[nouvelle]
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
        raise NotImplementedError(poison_type)
    return X_poisoned, y_poisoned, is_poisoned
