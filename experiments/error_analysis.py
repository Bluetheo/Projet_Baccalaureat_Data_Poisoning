import numpy as np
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

SEEDS = [0, 1, 2]
RATE = 0.10        # taux de poison analysé
REMOVAL = 0.10     # part de lignes retirées (comme dans la mitigation)
TYPES = ["P1", "P2", "P3", "P3_cat", "P4"]

# =====================================================================
# Partie 1 : quelles lignes le détecteur retire-t-il, et lesquelles lui échappent ?
# =====================================================================
rows = []
for poison_type in TYPES:
    for seed in SEEDS:
        X_p, y_p, is_p = generate_poison(X_train, y_train, poison_type=poison_type,
                                         poison_rate=RATE, random_seed=seed)
        y_obs = y_p.to_numpy()                      # étiquettes vues par le modèle
        # étiquettes d'origine (avant retournement) : seulement différentes pour P1 et P2
        y_orig = y_train.to_numpy() if poison_type in ("P1", "P2") else y_obs

        X_p = fill_missing(X_p)
        X_prep = build_preprocessor().fit_transform(X_p)
        pred_probs = oof_probabilities(X_prep, y_p, random_state=seed)

        scores = {"cleanlab": cleanlab_score(pred_probs, y_p), "zscore": zscore_score(X_p)}
        for det, s in scores.items():
            keep = keep_mask(s, REMOVAL)
            removed = ~keep
            fp = removed & ~is_p          # lignes saines retirées à tort
            tp = removed & is_p           # poison retiré
            fn = keep & is_p              # poison qui échappe
            rows.append({
                "poison_type": poison_type, "detector": det, "seed": seed,
                "lignes_retirees": removed.sum(),
                "part_poison_parmi_retirees": tp.sum() / removed.sum(),
                "part_du_poison_retiree": tp.sum() / is_p.sum(),
                # faux positifs : à quoi ressemblent les lignes saines retirées ?
                "fp_part_oui": y_obs[fp].mean(),
                "propres_part_oui": y_obs[~is_p].mean(),
                # faux négatifs : quel poison échappe ? (P1/P2 : étiquette d'origine)
                "orig_oui_poison_retire": y_orig[tp].mean() if tp.sum() else np.nan,
                "orig_oui_poison_echappe": y_orig[fn].mean() if fn.sum() else np.nan,
                # effet sur l'équilibre des classes du jeu d'entraînement
                "oui_train_avant": y_obs.mean(),
                "oui_train_apres": y_obs[keep].mean(),
            })
    print(f"{poison_type} : analyse des lignes terminée")

err = pd.DataFrame(rows)
Path("results/csv").mkdir(parents=True, exist_ok=True)
err.to_csv("results/csv/error_analysis.csv", index=False)
err_summary = err.groupby(["poison_type", "detector"]).mean(numeric_only=True).drop(columns="seed").reset_index()
err_summary.to_csv("results/csv/error_analysis_summary.csv", index=False)

# =====================================================================
# Partie 2 : test de l'hypothèse "effet de seuil" sur des données SANS poison
# On nettoie avec Cleanlab, puis on regarde la part de "oui" dans le train
# et la part de "oui" prédits sur le test.
# =====================================================================
models = {"logistic_regression": get_logistic_regression, "random_forest": get_random_forest}
ctrl_rows = []
for seed in SEEDS:
    X_c = fill_missing(X_train)
    prep = build_preprocessor()
    X_c_prep = prep.fit_transform(X_c)
    X_test_prep = prep.transform(X_test)
    y_c = y_train.to_numpy()
    probs = oof_probabilities(X_c_prep, y_c, random_state=seed)
    keep = keep_mask(cleanlab_score(probs, y_c), REMOVAL)

    for scenario, mask in [("propre", np.ones(len(y_c), dtype=bool)), ("propre + nettoyage cleanlab", keep)]:
        for name, builder in models.items():
            model = builder(random_state=seed)
            model.fit(X_c_prep[mask], y_c[mask])
            m = evaluate_model(model, X_test_prep, y_test)
            ctrl_rows.append({
                "scenario": scenario, "model": name, "seed": seed,
                "oui_dans_train": y_c[mask].mean(),
                "oui_predits_sur_test": model.predict(X_test_prep).mean(),
                "oui_reels_sur_test": float(np.mean(y_test)),
                "f1": m["f1"], "recall": m["recall"], "precision": m["precision"], "roc_auc": m["roc_auc"],
            })
ctrl = pd.DataFrame(ctrl_rows)
ctrl.to_csv("results/csv/threshold_control.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
print("\n=== Lignes retirées (moyenne des 3 seeds, 10 % de poison, 10 % retiré) ===")
print(err_summary.round(3).to_string(index=False))
print("\n=== Contrôle sur données propres : effet du nettoyage Cleanlab ===")
print(ctrl.groupby(["model", "scenario"]).mean(numeric_only=True).drop(columns="seed").round(3))