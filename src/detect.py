import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score, precision_score, recall_score, f1_score
)

from src.poison import COLONNES_NOMBRES


def zscore_score(X):
    """Score = plus grand écart (en écarts-types) sur les colonnes numériques."""
    nums = X[COLONNES_NOMBRES].astype(float)
    z = (nums - nums.mean()) / nums.std()
    return z.abs().max(axis=1).to_numpy()


def isolation_forest_score(X_prep, random_state=42):
    """Score = degré d'anormalité selon Isolation Forest."""
    model = IsolationForest(n_estimators=200, random_state=random_state)
    model.fit(X_prep)
    return -model.score_samples(X_prep)  # le signe moins : haut = suspect


def detection_metrics(is_poisoned, scores, flag_rate=0.10):
    """Compare les scores à la vérité is_poisoned.

    - pr_auc : qualité du classement des lignes, sans choisir de seuil
    - pr_auc_random : valeur qu'aurait un détecteur au hasard
      (= proportion de lignes poisonnées)
    - precision / recall / f1 : en marquant suspectes les flag_rate (10 %)
      de lignes les plus suspectes. Ce 10 % est arbitraire, on choisira
      un vrai seuil en semaine 7.
    """
    is_poisoned = np.asarray(is_poisoned, dtype=bool)
    k = int(len(scores) * flag_rate)
    flagged = np.zeros(len(scores), dtype=bool)
    flagged[np.argsort(scores)[::-1][:k]] = True

    return {
        "pr_auc": average_precision_score(is_poisoned, scores),
        "pr_auc_random": is_poisoned.mean(),
        "precision": precision_score(is_poisoned, flagged, zero_division=0),
        "recall": recall_score(is_poisoned, flagged, zero_division=0),
        "f1": f1_score(is_poisoned, flagged, zero_division=0),
    }