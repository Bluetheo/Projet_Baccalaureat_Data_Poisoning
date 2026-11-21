import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import average_precision_score, roc_auc_score
from cleanlab.rank import get_label_quality_scores
from src.poison import COLONNES_NOMBRES

def zscore_score(X):
    nums = X[COLONNES_NOMBRES].astype(float)
    z = (nums - nums.mean()) / nums.std()
    return z.abs().max(axis=1).to_numpy()
def isolation_forest_score(X_prep, random_state=42):
    model = IsolationForest(n_estimators=200, random_state=random_state)
    model.fit(X_prep)
    return -model.score_samples(X_prep)
def oof_probabilities(X_prep, y, random_state=42):
    model = LogisticRegression(max_iter=1000, random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    return cross_val_predict(model, X_prep, y, cv=cv, method="predict_proba")
def consistency_score(pred_probs, y):
    y = np.asarray(y).astype(int)
    return 1 - pred_probs[np.arange(len(y)), y]
def cleanlab_score(pred_probs, y):
    y = np.asarray(y).astype(int)
    return 1 - get_label_quality_scores(y, pred_probs, adjust_pred_probs=True)
def keep_mask(scores, removal_rate=0.10):
    scores = np.asarray(scores)
    k = int(len(scores) * removal_rate)
    keep = np.ones(len(scores), dtype=bool)
    keep[np.argsort(scores)[::-1][:k]] = False
    return keep


def detection_metrics(is_poisoned, scores, flag_rate=0.10):
    """Qualité d'un détecteur : la détection est vue comme une classification propre / empoisonnée.
    PR-AUC et ROC-AUC utilisent le score complet ; précision, rappel et F1 utilisent les
    flag_rate (10 %) lignes les plus suspectes."""
    is_poisoned = np.asarray(is_poisoned).astype(bool)
    scores = np.asarray(scores)
    k = max(int(len(scores) * flag_rate), 1)
    flagged = np.zeros(len(scores), dtype=bool)
    flagged[np.argsort(scores)[::-1][:k]] = True
    vrais_positifs = int((flagged & is_poisoned).sum())
    precision = vrais_positifs / flagged.sum()
    recall = vrais_positifs / max(int(is_poisoned.sum()), 1)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    deux_classes = 0 < is_poisoned.sum() < len(is_poisoned)
    return {
        "pr_auc": average_precision_score(is_poisoned, scores) if deux_classes else np.nan,
        "pr_auc_random": float(is_poisoned.mean()),
        "roc_auc": roc_auc_score(is_poisoned, scores) if deux_classes else np.nan,
        "precision": precision, "recall": recall, "f1": f1,
    }
