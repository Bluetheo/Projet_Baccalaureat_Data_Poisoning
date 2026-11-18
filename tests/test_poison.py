"""Tests automatiques de src/poison.py et du decoupage des donnees.

Lancer depuis la racine du projet :
    python -m tests.test_poison

Le script s'arrete avec une erreur (AssertionError) des qu'un test echoue.
"""
import numpy as np
import pandas as pd

from src.data import loading_bank_data
from src.split import split_data
from src.poison import generate_poison, COLONNES_NOMBRES, COLONNES_TEXTE, N_COLONNES_CORROMPUES

RATE = 0.10
SEED = 42

_cache = {}


def donnees_train():
    """Charge les donnees une seule fois et renvoie le jeu d'entrainement propre."""
    if "train" not in _cache:
        X, y = loading_bank_data()
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
        _cache["train"] = (X_train.reset_index(drop=True), y_train.reset_index(drop=True))
    return _cache["train"]


def lignes_modifiees(X_avant, X_apres, colonnes):
    """Tableau booleen (lignes x colonnes) : True si la valeur a change. Les NaN egaux comptent comme identiques."""
    a = X_avant[colonnes].astype(object).where(X_avant[colonnes].notna(), "__NA__")
    b = X_apres[colonnes].astype(object).where(X_apres[colonnes].notna(), "__NA__")
    return (a.values != b.values)


# ---------------------------------------------------------------- donnees

def test_donnees_brutes():
    X, y = loading_bank_data()
    assert X.shape == (45211, 16), f"forme inattendue : {X.shape}"
    assert set(y.unique()) == {0, 1}, "la cible doit contenir seulement 0 et 1"
    assert y.isna().sum() == 0, "la cible ne doit pas avoir de valeur manquante"
    assert abs(y.mean() - 0.117) < 0.005, f"proportion de yes inattendue : {y.mean():.3f}"
    for col in COLONNES_NOMBRES + COLONNES_TEXTE:
        assert col in X.columns, f"colonne absente : {col}"


def test_split_70_15_15():
    X, y = loading_bank_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    n = len(y)
    assert len(y_train) + len(y_val) + len(y_test) == n, "des lignes ont ete perdues"
    assert abs(len(y_train) / n - 0.70) < 0.01
    assert abs(len(y_val) / n - 0.15) < 0.01
    assert abs(len(y_test) / n - 0.15) < 0.01
    # aucune ligne partagee entre les trois jeux
    assert not (set(X_train.index) & set(X_test.index)), "train et test se chevauchent"
    assert not (set(X_train.index) & set(X_val.index)), "train et validation se chevauchent"
    assert not (set(X_val.index) & set(X_test.index)), "validation et test se chevauchent"
    # stratification : meme proportion de yes partout
    for nom, part in [("train", y_train), ("val", y_val), ("test", y_test)]:
        assert abs(part.mean() - y.mean()) < 0.005, f"{nom} mal stratifie : {part.mean():.3f}"


def test_split_reproductible():
    X, y = loading_bank_data()
    a = split_data(X, y)
    b = split_data(X, y)
    assert a[0].index.equals(b[0].index), "le split doit etre identique a chaque execution"
    assert a[2].index.equals(b[2].index)


# ---------------------------------------------------------------- P1

def test_p1_labels_aleatoires():
    X, y = donnees_train()
    Xp, yp, est_poison = generate_poison(X, y, "P1", RATE, SEED)
    n_attendu = int(len(y) * RATE)
    assert len(yp) == len(y) and len(Xp) == len(X), "P1 ne doit pas changer le nombre de lignes"
    assert est_poison.sum() == n_attendu
    change = (yp.values != y.values)
    assert (change == est_poison).all(), "les labels changes doivent etre exactement les lignes marquees"
    assert not lignes_modifiees(X, Xp, list(X.columns)).any(), "P1 ne doit pas toucher aux variables"


# ---------------------------------------------------------------- P2

def test_p2_retournement_cible():
    X, y = donnees_train()
    Xp, yp, est_poison = generate_poison(X, y, "P2", RATE, SEED)
    n_attendu = min(int(len(y) * RATE), int((y == 1).sum()))
    assert est_poison.sum() == n_attendu
    assert (y.values[est_poison] == 1).all(), "P2 ne doit viser que des 'yes'"
    assert (yp.values[est_poison] == 0).all(), "les 'yes' vises doivent devenir 'no'"
    assert (yp.values[~est_poison] == y.values[~est_poison]).all(), "les autres labels ne changent pas"
    assert yp.sum() == y.sum() - n_attendu
    assert not lignes_modifiees(X, Xp, list(X.columns)).any(), "P2 ne doit pas toucher aux variables"


def test_p2_plafond():
    """A 20 %, il n'y a pas assez de 'yes' : P2 doit s'arreter au nombre de 'yes' disponibles."""
    X, y = donnees_train()
    _, yp, est_poison = generate_poison(X, y, "P2", 0.20, SEED)
    assert est_poison.sum() == int((y == 1).sum()), "P2 a 20 % doit retourner tous les 'yes'"
    assert yp.sum() == 0


# ---------------------------------------------------------------- P3

def test_p3_bruit_numerique():
    X, y = donnees_train()
    Xp, yp, est_poison = generate_poison(X, y, "P3", RATE, SEED)
    assert len(Xp) == len(X)
    assert est_poison.sum() == int(len(y) * RATE)
    assert (yp.values == y.values).all(), "P3 ne doit pas toucher aux labels"
    assert not lignes_modifiees(X, Xp, COLONNES_TEXTE).any(), "P3 ne doit pas toucher aux variables textuelles"
    modif = lignes_modifiees(X, Xp, COLONNES_NOMBRES)
    assert not modif[~est_poison].any(), "les lignes saines doivent rester identiques"
    assert modif[est_poison].any(axis=1).all(), "chaque ligne empoisonnee doit avoir au moins une valeur bruitee"


# ---------------------------------------------------------------- P3_cat

def test_p3_cat_modalites():
    X, y = donnees_train()
    Xp, yp, est_poison = generate_poison(X, y, "P3_cat", RATE, SEED)
    assert len(Xp) == len(X)
    assert est_poison.sum() == int(len(y) * RATE)
    assert (yp.values == y.values).all(), "P3_cat ne doit pas toucher aux labels"
    assert not lignes_modifiees(X, Xp, COLONNES_NOMBRES).any(), "P3_cat ne doit pas toucher aux variables numeriques"
    modif = lignes_modifiees(X, Xp, COLONNES_TEXTE)
    assert not modif[~est_poison].any(), "les lignes saines doivent rester identiques"
    assert (modif[est_poison].sum(axis=1) == N_COLONNES_CORROMPUES).all(), \
        f"chaque ligne empoisonnee doit avoir exactement {N_COLONNES_CORROMPUES} colonnes modifiees"
    # valeurs plausibles : la nouvelle modalite existait deja dans la colonne
    for col in COLONNES_TEXTE:
        connues = set(X[col].dropna().unique())
        nouvelles = set(Xp[col].dropna().unique())
        assert nouvelles <= connues, f"modalite inventee dans {col} : {nouvelles - connues}"


# ---------------------------------------------------------------- P4

def test_p4_injection():
    X, y = donnees_train()
    Xp, yp, est_poison = generate_poison(X, y, "P4", RATE, SEED)
    n, n_ajout = len(y), int(len(y) * RATE)
    assert len(Xp) == n + n_ajout and len(yp) == n + n_ajout, "P4 doit AJOUTER des lignes"
    assert len(est_poison) == n + n_ajout
    assert not est_poison[:n].any() and est_poison[n:].all(), "seules les lignes ajoutees sont marquees"
    # les n premieres lignes sont intactes
    assert not lignes_modifiees(X, Xp.iloc[:n].reset_index(drop=True), list(X.columns)).any()
    assert (yp.values[:n] == y.values).all()
    # les lignes ajoutees viennent de lignes existantes (memes variables textuelles, labels valides)
    existantes = set(map(tuple, X[COLONNES_TEXTE].astype(str).values))
    ajoutees = set(map(tuple, Xp.iloc[n:][COLONNES_TEXTE].astype(str).values))
    assert ajoutees <= existantes, "une ligne injectee a des modalites qui n'existent pas dans les donnees"
    assert set(yp.iloc[n:].unique()) <= {0, 1}


# ---------------------------------------------------------------- general

def test_taux_zero():
    X, y = donnees_train()
    for type_poison in ["P1", "P2", "P3", "P3_cat", "P4"]:
        Xp, yp, est_poison = generate_poison(X, y, type_poison, 0.0, SEED)
        assert est_poison.sum() == 0, f"{type_poison} a 0 % ne doit rien empoisonner"
        assert len(Xp) == len(X)
        assert (yp.values == y.values).all()


def test_reproductible_et_graine():
    X, y = donnees_train()
    for type_poison in ["P1", "P2", "P3", "P3_cat", "P4"]:
        _, y1, p1 = generate_poison(X, y, type_poison, RATE, 0)
        _, y2, p2 = generate_poison(X, y, type_poison, RATE, 0)
        assert (p1 == p2).all() and (y1.values == y2.values).all(), f"{type_poison} n'est pas reproductible"
        _, _, p3 = generate_poison(X, y, type_poison, RATE, 1)
        if type_poison != "P4":  # pour P4, les lignes marquees sont toujours les dernieres
            assert not (p1 == p3).all(), f"{type_poison} : deux graines donnent les memes lignes"


def test_entrees_non_modifiees():
    """generate_poison ne doit jamais modifier les donnees d'origine."""
    X, y = donnees_train()
    X_copie, y_copie = X.copy(), y.copy()
    for type_poison in ["P1", "P2", "P3", "P3_cat", "P4"]:
        generate_poison(X, y, type_poison, RATE, SEED)
    assert X.equals(X_copie) and y.equals(y_copie), "les donnees d'entree ont ete modifiees"


def test_type_inconnu():
    X, y = donnees_train()
    try:
        generate_poison(X, y, "P99", RATE, SEED)
    except NotImplementedError:
        return
    raise AssertionError("un type de poison inconnu doit lever NotImplementedError")


if __name__ == "__main__":
    tests = [(nom, f) for nom, f in sorted(globals().items()) if nom.startswith("test_") and callable(f)]
    echecs = 0
    for nom, f in tests:
        try:
            f()
            print(f"OK      {nom}")
        except AssertionError as e:
            echecs += 1
            print(f"ECHEC   {nom} : {e}")
    print(f"\n{len(tests) - echecs}/{len(tests)} tests reussis")
    raise SystemExit(1 if echecs else 0)