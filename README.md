# Projet Baccalauréat : Data Poisoning sur Bank Marketing

Nous allons simuler des attaques d'empoisonnement de données sur l'UCI Bank Marketing (id=222, 45 211 lignes, 16 variables, environ 11,7 % de "yes").
On mesure l'impact sur une régression logistique et une forêt aléatoire, on détecte les lignes suspectes, on les retire, on réentraîne les modèles puis on compare les résultats.

**Auteur :** Théo Darribau


## Types de poison étudiés


| Code | Attaque | Description |
|---|---|---|
| P1 | Label flip aléatoire | Une part des étiquettes est inversée au hasard |
| P2 | Label flip ciblé | Seules des étiquettes "yes" sont passées à "no" |
| P3 | Feature poisoning | Bruit gaussien (1 écart-type) sur les colonnes numériques |
| P3_cat | Feature poisoning (catégoriel) | 3 colonnes catégorielles sur 9 remplacées par une autre modalité existante |
| P4 | Injection | Lignes dupliquées avec bruit, ajoutées au jeu d'entraînement |
 
Le poison n'est appliqué qu'au jeu d'entraînement.


## Installation
 
Python 3.10 ou plus récent, et un accès internet (le dataset est téléchargé via `ucimlrepo`).
 
```bash
git clone https://github.com/Bluetheo/Projet_Baccalaureat_Data_Poisoning.git
cd Projet_Baccalaureat_Data_Poisoning
python3 -m venv venv
source venv/bin/activate          
pip install -r requirements.txt
python verify_setup.py            # vérifie que tout est installé
```

## Reproduction de l'experience minimale

Dataset propre, puis 10 % de label poisoning, entraînement, détection, nettoyage et réentraînement :
 
```bash
python -m experiments.demo_minimal
```

Le script affiche chaque étape, puis un tableau avec les quatre scénarios, évalués sur le jeu de test propre :

- `propre` : entraînement sur les données non modifiées ;
- `empoisonne` : entraînement sur les données empoisonnées ;
- `nettoye` : environ 10 % des lignes les plus suspectes (selon Cleanlab) sont retirées, puis on réentraîne ;
- `controle` : même nettoyage appliqué à des données **propres**.

Il faut comparer `nettoye` à `controle` (pas à `propre`) : retirer 10 % des lignes change à lui seul le seuil du modèle et fait monter le F1

### Experience minimale avec options

Options : `--type` (P1, P2, P3, P3_cat, P4), `--rate` (par ex. 0.05) et `--seed`.

```bash
python -m experiments.demo_minimal --type P2 --rate 0.05 --seed 1
```

## Reproduction complete du projet

Les scripts s'exécutent dans l'ordre ci-dessous, depuis la racine du projet. Les graines (0, 1, 2) sont fixées. Les CSV sont écrits dans `results/csv/` et les figures dans `results/figures/`.

### 1. Pour le modele des données propre 

```
python -m experiments.baseline  
```

### 2. L'impact des 5 poisons sur les données propre

```
python -m experiments.poisoning_experiments
```

### 3. Comparaison des détecteurs

```
python -m experiments.detection_experiments
```

### 4. Nettoyage, réentraînement et contrôle

```
python -m experiments.mitigation_experiments
```

### 5. Figures du rapport

```
python -m experiments.make_figures
```

### 6. Tableau final avec écart-type

```
python -m experiments.make_table
```

### 7. Analyse des erreurs et effet de seuil

```
python -m experiments.error_analysis
```


### 8. Test du générateur de poison

```
python -m tests.test_poison
```

Lance 13 tests avec `assert` : forme et proportions des données, split 70/15/15 sans chevauchement, et le comportement de chaque poison (P1, P2, P3, P3_cat, P4). 
Affiche `OK` ou `ECHEC` pour chaque test et `13/13 tests reussis` si tout passe.



## Architecture du projet

```
Projet_Baccalaureat_Data_Poisoning/
├── data/
│   ├── raw/                          # Réservé aux données brutes (le jeu est téléchargé à l'exécution via ucimlrepo)
│   ├── processed/                    # Réservé aux données prétraitées
│   └── poisoned/                     # Réservé aux données empoisonnées
├── notebooks/
│   └── exploration.ipynb             # Courte analyse exploratoire (cible, valeurs manquantes, variables)
├── src/
│   ├── data.py                       # Chargement de Bank Marketing (loading_bank_data)
│   ├── split.py                      # Découpage stratifié 70 / 15 / 15
│   ├── preprocessing.py              # Valeurs manquantes, OneHotEncoder et StandardScaler
│   ├── models.py                     # Régression logistique et forêt aléatoire
│   ├── evaluate.py                   # Métriques (accuracy, F1, ROC-AUC, matrice de confusion...)
│   ├── poison.py                     # Générateur de poison P1, P2, P3, P3_cat, P4 (generate_poison)
│   ├── detect.py                     # Détecteurs, masque de nettoyage et métriques de détection
│   └── utils.py                      # Fonctions de figures (matplotlib)
├── experiments/
│   ├── baseline.py                   # Référence sur données propres
│   ├── poisoning_experiments.py      # Impact des poisons selon le type et le taux
│   ├── detection_experiments.py      # Comparaison des détecteurs
│   ├── mitigation_experiments.py     # Nettoyage, réentraînement et contrôle
│   ├── make_figures.py               # Figures 1 à 6 du rapport
│   ├── make_table.py                 # Tableau final avec écart-type
│   ├── error_analysis.py             # Analyse des erreurs et effet de seuil
│   └── demo_minimal.py               # Expérience minimale : 10 % de label flip, de bout en bout
├── results/
│   ├── csv/                          # Résultats bruts et tableaux (générés par les scripts)
│   └── figures/                      # Figures (générées par les scripts)
├── tests/
│   └── test_poison.py                # Vérifie le générateur de poison
├── verify_setup.py                   # Vérifie l'installation et le chargement des données
├── requirements.txt                  # Dépendances Python
├── .gitignore
└── README.md
```


## Utilisation d'outils d'IA

Voir la section 9 du rapport (`Rapport.md`).

