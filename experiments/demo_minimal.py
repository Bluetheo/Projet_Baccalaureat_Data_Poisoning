"""
Experience minimale reproductible :
dataset propre -> label poisoning -> entrainement -> detection -> nettoyage -> reentrainement

Lancer (depuis la racine du projet) :
    python -m experiments.demo_minimal
Options (facultatives, pas besoin de modifier le code) :
    --type P1|P2|P3|P3_cat|P4   type de poison (defaut P1 = label flip aleatoire)
    --rate 0.10          part de lignes empoisonnees (defaut 10 %)
    --seed 0             graine aleatoire
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import loading_bank_data
from src.split import split_data
from src.preprocessing import build_preprocessor, fill_missing
from src.models import get_logistic_regression, get_random_forest
from src.evaluate import evaluate_model
from src.poison import generate_poison
from src.detect import oof_probabilities, cleanlab_score, keep_mask

parser = argparse.ArgumentParser()
parser.add_argument("--type", default="P1", choices=["P1", "P2", "P3", "P3_cat", "P4"])
parser.add_argument("--rate", type=float, default=0.10)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

MODELES = {"logistic_regression": get_logistic_regression, "random_forest": get_random_forest}

# 1. Donnees propres + decoupage (le test reste toujours propre)
print("1. Chargement et decoupage des donnees")
X, y = loading_bank_data()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
X_test = fill_missing(X_test)
print(f"   train={len(X_train)}  test={len(X_test)}  part de 'oui'={y_train.mean():.3f}")

# 2. Empoisonnement du jeu d'entrainement
print(f"\n2. Empoisonnement : {args.type}, taux {args.rate:.0%}, seed {args.seed}")
X_p, y_p, is_p = generate_poison(X_train, y_train, poison_type=args.type,
                                 poison_rate=args.rate, random_seed=args.seed)
X_p = fill_missing(X_p)
X_clean = fill_missing(X_train)
print(f"   lignes empoisonnees : {int(is_p.sum())} sur {len(X_p)}")

# 3. Detection (Cleanlab sur probabilites out-of-fold)
print("\n3. Detection avec Cleanlab")
prep_p = build_preprocessor()
Xp_prep = prep_p.fit_transform(X_p)
probs = oof_probabilities(Xp_prep, y_p, random_state=args.seed)
scores = cleanlab_score(probs, y_p)

# 4. Nettoyage : on retire les 10 % de lignes les plus suspectes
print("\n4. Nettoyage : retrait des 10 % de lignes les plus suspectes")
keep = keep_mask(scores, 0.10)
removed = ~keep
retire_poison = int((removed & is_p).sum())
precision = retire_poison / removed.sum()
recall = retire_poison / max(int(is_p.sum()), 1)
print(f"   lignes retirees : {int(removed.sum())}")
print(f"   precision du retrait : {precision:.3f}   rappel : {recall:.3f}")

# 5. Reentrainement et evaluation sur le test propre
print("\n5. Entrainement et evaluation sur le test propre")
# controle : memes donnees propres, memes 10 % retires (voir README : necessaire pour interpreter le F1)
prep_c = build_preprocessor()
Xc_prep = prep_c.fit_transform(X_clean)
probs_c = oof_probabilities(Xc_prep, y_train, random_state=args.seed)
keep_c = keep_mask(cleanlab_score(probs_c, y_train), 0.10)

scenarios = {
    "propre":              (prep_c, Xc_prep, y_train.to_numpy(), np.ones(len(y_train), dtype=bool)),
    "empoisonne":          (prep_p, Xp_prep, y_p.to_numpy(), np.ones(len(y_p), dtype=bool)),
    "nettoye":             (prep_p, Xp_prep, y_p.to_numpy(), keep),
    "controle (propre + meme nettoyage)": (prep_c, Xc_prep, y_train.to_numpy(), keep_c),
}
rows = []
for nom_scenario, (prep, Xs, ys, mask) in scenarios.items():
    Xt = prep.transform(X_test)
    for nom_modele, builder in MODELES.items():
        model = builder(random_state=args.seed)
        model.fit(Xs[mask], ys[mask])
        m = evaluate_model(model, Xt, y_test)
        rows.append({"scenario": nom_scenario, "modele": nom_modele,
                     "f1": m["f1"], "roc_auc": m["roc_auc"],
                     "precision": m["precision"], "recall": m["recall"]})

res = pd.DataFrame(rows)
Path("results/csv").mkdir(parents=True, exist_ok=True)
sortie = f"results/csv/demo_minimal_{args.type}_{int(args.rate * 100)}pct.csv"
res.to_csv(sortie, index=False)

pd.set_option("display.width", 200)
print("\n=== Resultats (jeu de test propre) ===")
print(res.round(3).to_string(index=False))
print(f"\nResultats sauvegardes dans {sortie}")
print("Pour interpreter : compare 'nettoye' a 'controle', pas a 'propre' (voir README).")