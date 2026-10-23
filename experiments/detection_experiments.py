import pandas as pd
from pathlib import Path

from src.data import loading_bank_data
from src.split import split_data
from src.preprocessing import build_preprocessor, fill_missing
from src.poison import generate_poison
from src.detect import zscore_score, isolation_forest_score, detection_metrics

X, y = loading_bank_data()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

seeds = [0, 1, 2]
poison_configs = {
    "P1": [0.01, 0.05, 0.10, 0.20],
    "P2": [0.01, 0.05, 0.10, 0.20],
    "P3": [0.01, 0.05, 0.10, 0.20],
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

            for detector, scores in all_scores.items():
                m = detection_metrics(is_poisoned, scores)
                m.update(detector=detector, poison_type=poison_type,
                         poison_rate=rate, seed=seed)
                rows.append(m)

        print(f"{poison_type} taux={rate:.0%} termine")

results_df = pd.DataFrame(rows)
Path("results/csv").mkdir(parents=True, exist_ok=True)
results_df.to_csv("results/csv/detection_stats.csv", index=False)

summary = results_df.groupby(["poison_type", "poison_rate", "detector"]).agg(
    pr_auc=("pr_auc", "mean"),
    pr_auc_random=("pr_auc_random", "mean"),
    precision=("precision", "mean"),
    recall=("recall", "mean"),
    f1=("f1", "mean"),
).reset_index()
summary.to_csv("results/csv/detection_stats_summary.csv", index=False)

pd.set_option("display.width", 200)
print(summary.round(3).to_string(index=False))