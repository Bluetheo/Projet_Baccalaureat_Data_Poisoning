import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    average_precision_score, precision_score, recall_score, f1_score
)
from cleanlab.rank import get_label_quality_scores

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
    return -model.score_samples(X_prep)




def oof_probabilities(X_prep, y, random_state=42):
    """Probabilités out-of-fold : chaque ligne est prédite par un modèle
    qui ne l'a jamais vue à l'entraînement."""
    model = LogisticRegression(max_iter=1000, random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    return cross_val_predict(model, X_prep, y, cv=cv, method="predict_proba")


def consistency_score(pred_probs, y):
    """Score = 1 - probabilité donnée à l'étiquette observée."""
    y = np.asarray(y).astype(int)
    return 1 - pred_probs[np.arange(len(y)), y]


def cleanlab_score(pred_probs, y):
    """Score de qualité d'étiquette de Cleanlab (inversé : haut = suspect)."""
    y = np.asarray(y).astype(int)
    quality = get_label_quality_scores(y, pred_probs, adjust_pred_probs=True)
    return 1 - quality




def keep_mask(scores, removal_rate=0.10):
    """Masque booléen : True = ligne gardée, False = ligne retirée.
    On retire les removal_rate (10 %) de lignes les plus suspectes."""
    scores = np.asarray(scores)
    k = int(len(scores) * removal_rate)
    keep = np.ones(len(scores), dtype=bool)
    keep[np.argsort(scores)[::-1][:k]] = False
    return keep




def detection_metrics(is_poisoned, scores, flag_rate=0.10):
    """Compare les scores à la vérité is_poisoned.

    pr_auc : qualité du classement, sans choisir de seuil.
    pr_auc_random : valeur d'un détecteur au hasard (= part de lignes poisonnées).
    precision / recall / f1 : en marquant les flag_rate (10 %) de lignes les
    plus suspectes. Ce 10 % est arbitraire, le vrai seuil viendra en semaine 7.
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