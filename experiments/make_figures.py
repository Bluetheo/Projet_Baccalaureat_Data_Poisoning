import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src.data import loading_bank_data
from src.split import split_data
from src.preprocessing import build_preprocessor, fill_missing
from src.poison import generate_poison
from src.detect import (
    zscore_score, isolation_forest_score, oof_probabilities,
    consistency_score, cleanlab_score,
)
from src.utils import (
    plot_architecture, plot_performance_vs_poison_rate, plot_detector_comparison,
    plot_pr_curves, plot_score_distributions, plot_mitigation,
)

FIG = "results/figures"
RATE = 0.10                 # taux de poison utilisé pour les figures de détection
SEEDS = [0, 1, 2]
TYPES = ["P1", "P2", "P3", "P3_cat", "P4"]

# ---------- Figures construites à partir des CSV (rapides) ----------
plot_architecture(f"{FIG}/fig1_architecture.png")

summary = pd.read_csv("results/csv/poisoning_summary.csv")
plot_performance_vs_poison_rate(summary, f"{FIG}/fig2_performance_balanced_accuracy.png", "balanced_accuracy")
plot_performance_vs_poison_rate(summary, f"{FIG}/fig2_performance_f1.png", "f1")

mit = pd.read_csv("results/csv/mitigation_all.csv")
for model in mit["model"].unique():
    plot_mitigation(mit, f"{FIG}/fig5_mitigation_{model}.png", model)


# ---------- Figures de détection (on recalcule les scores à 10 % de poison) ----------
def combined_score(scores_dict):
    """Score combiné : moyenne des rangs (entre 0 et 1) de tous les détecteurs."""
    ranks = [pd.Series(s).rank(pct=True).to_numpy() for s in scores_dict.values()]
    return np.mean(ranks, axis=0)


X, y = loading_bank_data()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

rows, curves, dists = [], {}, {}
for poison_type in TYPES:
    for seed in SEEDS:
        X_p, y_p, is_poisoned = generate_poison(
            X_train, y_train, poison_type=poison_type, poison_rate=RATE, random_seed=seed,
        )
        X_p = fill_missing(X_p)
        X_prep = build_preprocessor().fit_transform(X_p)
        pred_probs = oof_probabilities(X_prep, y_p, random_state=seed)

        scores = {
            "zscore": zscore_score(X_p),
            "isolation_forest": isolation_forest_score(X_prep, random_state=seed),
            "consistency": consistency_score(pred_probs, y_p),
            "cleanlab": cleanlab_score(pred_probs, y_p),
        }
        scores["combined"] = combined_score(scores)

        for det, s in scores.items():
            rows.append({"poison_type": poison_type, "detector": det, "seed": seed,
                         "pr_auc": average_precision_score(is_poisoned, s),
                         "roc_auc": roc_auc_score(is_poisoned, s),
                         "pr_auc_random": is_poisoned.mean()})

        if seed == SEEDS[0]:   # courbes et distributions : une seule seed pour rester lisible
            curves[poison_type] = {
                "random": is_poisoned.mean(),
                "detectors": {det: precision_recall_curve(is_poisoned, s)[:2] for det, s in scores.items()},
            }
            dists[poison_type] = {"is_poisoned": is_poisoned, "scores": scores}
    print(f"{poison_type} : scores calculés")

det_df = pd.DataFrame(rows)
det_df.to_csv("results/csv/detection_at_10pct.csv", index=False)

plot_detector_comparison(det_df, f"{FIG}/fig3_detector_comparison.png",
                         title="PR-AUC des détecteurs à 10 % de poison (3 seeds)")
plot_pr_curves(curves, f"{FIG}/fig4_pr_curves.png")
plot_score_distributions(dists, f"{FIG}/fig6_score_distributions.png")