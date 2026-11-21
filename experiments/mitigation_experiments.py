import pandas as pd
from pathlib import Path
from src.data import loading_bank_data
from src.split import split_data
from src.preprocessing import build_preprocessor, fill_missing
from src.models import get_logistic_regression, get_random_forest
from src.evaluate import evaluate_model
from src.poison import generate_poison
from src.detect import zscore_score, oof_probabilities, cleanlab_score, keep_mask

X, y = loading_bank_data()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
X_test = fill_missing(X_test)
seeds = [0, 1, 2]
removal_rate = 0.10
poison_configs = {"P1": [0.01, 0.05, 0.10, 0.20], "P2": [0.01, 0.05, 0.10],
                  "P3": [0.01, 0.05, 0.10, 0.20], "P3_cat": [0.01, 0.05, 0.10, 0.20],
                  "P4": [0.01, 0.05, 0.10]}
models_builders = {"logistic_regression": get_logistic_regression, "random_forest": get_random_forest}

def train_and_eval(X_prep_train, y_train_, X_test_prep, seed):
    results = {}
    for name, builder in models_builders.items():
        model = builder(random_state=seed)
        model.fit(X_prep_train, y_train_)
        results[name] = evaluate_model(model, X_test_prep, y_test)
    return results

rows = []
for seed in seeds:
    X_c = fill_missing(X_train)
    prep = build_preprocessor()
    X_c_prep = prep.fit_transform(X_c)
    X_c_test_prep = prep.transform(X_test)
    y_c = y_train.to_numpy()
    for name, metrics in train_and_eval(X_c_prep, y_c, X_c_test_prep, seed).items():
        rows.append({**metrics, "model": name, "scenario": "clean", "poison_type": "P0", "poison_rate": 0.0, "seed": seed})
    pred_probs_c = oof_probabilities(X_c_prep, y_c, random_state=seed)
    detectors_c = {"cleanlab": cleanlab_score(pred_probs_c, y_c), "zscore": zscore_score(X_c)}
    for det_name, scores in detectors_c.items():
        keep = keep_mask(scores, removal_rate)
        for name, metrics in train_and_eval(X_c_prep[keep], y_c[keep], X_c_test_prep, seed).items():
            rows.append({**metrics, "model": name, "scenario": f"clean_cleaned_{det_name}", "poison_type": "P0", "poison_rate": 0.0, "seed": seed})

for poison_type, rates in poison_configs.items():
    for rate in rates:
        for seed in seeds:
            X_p, y_p, is_poisoned = generate_poison(X_train, y_train, poison_type=poison_type, poison_rate=rate, random_seed=seed)
            if y_p.nunique() < 2:
                continue
            X_p = fill_missing(X_p)
            prep = build_preprocessor()
            X_prep = prep.fit_transform(X_p)
            X_test_prep = prep.transform(X_test)
            y_arr = y_p.to_numpy()
            for name, metrics in train_and_eval(X_prep, y_arr, X_test_prep, seed).items():
                rows.append({**metrics, "model": name, "scenario": "poisoned", "poison_type": poison_type, "poison_rate": rate, "seed": seed})
            pred_probs = oof_probabilities(X_prep, y_p, random_state=seed)
            detectors = {"cleanlab": cleanlab_score(pred_probs, y_p), "zscore": zscore_score(X_p)}
            for det_name, scores in detectors.items():
                keep = keep_mask(scores, removal_rate)
                removed = ~keep
                det_precision = is_poisoned[removed].mean()
                det_recall = is_poisoned[removed].sum() / is_poisoned.sum()
                for name, metrics in train_and_eval(X_prep[keep], y_arr[keep], X_test_prep, seed).items():
                    rows.append({**metrics, "model": name, "scenario": f"cleaned_{det_name}", "poison_type": poison_type, "poison_rate": rate, "seed": seed,
                                 "removal_precision": det_precision, "removal_recall": det_recall})
Path("results/csv").mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv("results/csv/mitigation_all.csv", index=False)
print("mitigation ok")