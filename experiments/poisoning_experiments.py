import pandas as pd
from pathlib import Path

from src.data import loading_bank_data
from src.split import split_data
from src.preprocessing import build_preprocessor, fill_missing
from src.models import get_logistic_regression, get_random_forest
from src.evaluate import evaluate_model
from src.poison import generate_poison
from src.utils import plot_performance_vs_poison_rate

X, y = loading_bank_data()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
X_test = fill_missing(X_test)

seeds = [0, 1, 2]

poison_configs = {
    "P0": [0.0],
    "P1": [0.01, 0.05, 0.10, 0.20],
    "P2": [0.01, 0.05, 0.10, 0.20],
    "P3": [0.01, 0.05, 0.10, 0.20],
    "P3_cat": [0.01, 0.05, 0.10, 0.20],
    "P4": [0.01, 0.05, 0.10],
}

models_builders = {
    "logistic_regression": get_logistic_regression,
    "random_forest": get_random_forest,
}

rows = []
for poison_type, rates in poison_configs.items():
    for rate in rates:
        for seed in seeds:
            if poison_type == "P0":
                X_train_p, y_train_p = X_train.copy(), y_train.copy()
            else:
                X_train_p, y_train_p, _ = generate_poison(
                    X_train, y_train, poison_type=poison_type,
                    poison_rate=rate, random_seed=seed,
                )

            # si le poison a effacé une classe entière, on ne peut pas entraîner
            if pd.Series(y_train_p).nunique() < 2:
                print(f"  -> {poison_type} taux={rate:.0%} seed={seed} : "
                      f"une seule classe restante, configuration ignorée")
                continue

            X_train_p = fill_missing(X_train_p)
            preprocessor = build_preprocessor()
            X_train_prep = preprocessor.fit_transform(X_train_p)
            X_test_prep = preprocessor.transform(X_test)

            for name, builder in models_builders.items():
                model = builder(random_state=seed)
                model.fit(X_train_prep, y_train_p)
                metrics = evaluate_model(model, X_test_prep, y_test)
                metrics["model"] = name
                metrics["poison_type"] = poison_type
                metrics["poison_rate"] = rate
                metrics["seed"] = seed
                rows.append(metrics)

        print(f"{poison_type} taux={rate:.0%} termine")

results_df = pd.DataFrame(rows)
raw_path = Path("results/csv/poisoning_all.csv")
raw_path.parent.mkdir(parents=True, exist_ok=True)
results_df.to_csv(raw_path, index=False)
print(f"\nResultats bruts sauvegardes dans {raw_path}")

agg = results_df.groupby(["poison_type", "poison_rate", "model"]).agg(
    f1_mean=("f1", "mean"),
    f1_std=("f1", "std"),
    balanced_accuracy_mean=("balanced_accuracy", "mean"),
    balanced_accuracy_std=("balanced_accuracy", "std"),
    roc_auc_mean=("roc_auc", "mean"),
    roc_auc_std=("roc_auc", "std"),
).reset_index()

agg_path = Path("results/csv/poisoning_summary.csv")
agg.to_csv(agg_path, index=False)
print(f"Resume sauvegarde dans {agg_path}")

plot_performance_vs_poison_rate(agg, "results/figures/performance_vs_poison_rate.png")
