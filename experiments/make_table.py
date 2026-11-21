import pandas as pd
from pathlib import Path

df = pd.read_csv("results/csv/mitigation_all.csv")

NOMS_POISON = {"P1": "Label flip aléatoire", "P2": "Label flip ciblé",
               "P3": "Feature (numérique)", "P3_cat": "Feature (catégorielle)",
               "P4": "Injection"}
NOMS_MODELE = {"logistic_regression": "LR", "random_forest": "RF"}
DETECTEURS = ["cleanlab", "zscore"]


def ms(sub, col):
    """Moyenne et écart-type sur les seeds."""
    return sub[col].mean(), sub[col].std()


def ajoute(ligne, nom, valeurs):
    ligne[nom], ligne[nom + " (std)"] = valeurs


lignes = []

# --- Ligne de référence : aucun poison ---
for model in ["random_forest", "logistic_regression"]:
    ref = df[(df["poison_type"] == "P0") & (df["model"] == model)]
    ligne = {"Poisoning": "Aucun", "Taux": "0 %", "Modèle": NOMS_MODELE[model], "Détecteur": "-"}
    ajoute(ligne, "F1 test", ms(ref[ref["scenario"] == "clean"], "f1"))
    ajoute(ligne, "Det. Précision", (None, None))
    ajoute(ligne, "Det. Recall", (None, None))
    ajoute(ligne, "F1 après nettoyage", (None, None))
    ajoute(ligne, "F1 contrôle", ms(ref[ref["scenario"] == "clean_cleaned_cleanlab"], "f1"))
    lignes.append(ligne)

# --- Lignes empoisonnées ---
for poison_type in ["P1", "P2", "P3", "P3_cat", "P4"]:
    taux = sorted(df[df["poison_type"] == poison_type]["poison_rate"].unique())
    for rate in taux:
        for model in ["random_forest", "logistic_regression"]:
            base = df[(df["poison_type"] == poison_type) & (df["poison_rate"] == rate) & (df["model"] == model)]
            for det in DETECTEURS:
                cleaned = base[base["scenario"] == f"cleaned_{det}"]
                ctrl = df[(df["poison_type"] == "P0") & (df["model"] == model)
                          & (df["scenario"] == f"clean_cleaned_{det}")]
                ligne = {"Poisoning": NOMS_POISON[poison_type], "Taux": f"{rate:.0%}",
                         "Modèle": NOMS_MODELE[model], "Détecteur": det}
                ajoute(ligne, "F1 test", ms(base[base["scenario"] == "poisoned"], "f1"))
                ajoute(ligne, "Det. Précision", ms(cleaned, "removal_precision"))
                ajoute(ligne, "Det. Recall", ms(cleaned, "removal_recall"))
                ajoute(ligne, "F1 après nettoyage", ms(cleaned, "f1"))
                ajoute(ligne, "F1 contrôle", ms(ctrl, "f1"))
                lignes.append(ligne)

table = pd.DataFrame(lignes)
Path("results/csv").mkdir(parents=True, exist_ok=True)
table.to_csv("results/csv/tableau_final.csv", index=False)   # valeurs numériques (moyenne et std séparées)

# Version lisible pour le rapport : "moyenne ± écart-type"
COLS = ["F1 test", "Det. Précision", "Det. Recall", "F1 après nettoyage", "F1 contrôle"]
lisible = table[["Poisoning", "Taux", "Modèle", "Détecteur"]].copy()
for c in COLS:
    lisible[c] = [
        "-" if pd.isna(m) else f"{m:.3f} ± {0 if pd.isna(s) else s:.3f}"
        for m, s in zip(table[c], table[c + " (std)"])
    ]
lisible.to_csv("results/csv/tableau_final_lisible.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
print(lisible.to_string(index=False))