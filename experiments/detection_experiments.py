import pandas as pd
from pathlib import Path

from src.data import loading_bank_data
from src.split import split_data
from src.preprocessing import build_preprocessor, fill_missing
from src.poison import generate_poison
from src.detect import (
    zscore_score, isolation_forest_score, oof_probabilities,
    consistency_score, cleanlab_score, detection_metrics,
)

X, y = loading_bank_data()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

seeds = [0, 1, 2]
poison_configs = {
    "P1": [0.01, 0.05, 0.10, 0.20],
    "P2": [0.01, 0.05, 0.10, 0.20],
    "P3": [0.01, 0.05, 0.10, 0.20],
    "P3_cat": [0.01, 0.05, 0.10, 0.20],
    "P4": [0.01, 0.05, 0.10],
}

rows = []
for poison_type, rates in poison_configs.items():
    for rate in rates:
        for seed in seeds:
            X_p, y_p, is_poisoned = generate_poison(
                X_train, y_train, poison_type=poison_type,
                poison_rate=rate, random_seed=seed,
            )
            X_p = fill_missing(X_p)
            X_prep = build_preprocessor().fit_transform(X_p)

            all_scores = {
                "zscore": zscore_score(X_p),
                "isolation_forest": isolation_forest_score(X_prep, random_state=seed),
            }

            # détecteurs basés sur un modèle : impossible s'il ne reste qu'une classe
            if pd.Series(y_p).nunique() >= 2:
                pred_probs = oof_probabilities(X_prep, y_p, random_state=seed)
                all_scores["consistency"] = consistency_score(pred_probs, y_p)
                all_scores["cleanlab"] = cleanlab_score(pred_probs, y_p)

            for detector, scores in all_scores.items():
                m = detection_metrics(is_poisoned, scores)
                m.update(detector=detector, poison_type=poison_type,
                         poison_rate=rate, seed=seed)
                rows.append(m)

        print(f"{poison_type} taux={rate:.0%} termine")

results_df = pd.DataFrame(rows)
Path("results/csv").mkdir(parents=True, exist_ok=True)
results_df.to_csv("results/csv/detection_all.csv", index=False)

summary = results_df.groupby(["poison_type", "poison_rate", "detector"]).agg(
    pr_auc=("pr_auc", "mean"),
    pr_auc_random=("pr_auc_random", "mean"),
    roc_auc=("roc_auc", "mean"),
    precision=("precision", "mean"),
    recall=("recall", "mean"),
    f1=("f1", "mean"),
).reset_index()
# lift = combien de fois mieux que le hasard (PR-AUC / part de poison)
summary["lift"] = summary["pr_auc"] / summary["pr_auc_random"]
summary.to_csv("results/csv/detection_summary.csv", index=False)

pd.set_option("display.width", 220)
print(summary.round(3).to_string(index=False))
print("\n=== Lift (PR-AUC / hasard) ===")
print(summary.pivot_table(index=["poison_type", "poison_rate"], columns="detector", values="lift").round(2))
print("\n=== ROC-AUC de detection (0.5 = hasard) ===")
print(summary.pivot_table(index=["poison_type", "poison_rate"], columns="detector", values="roc_auc").round(3))