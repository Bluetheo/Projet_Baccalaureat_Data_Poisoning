# Détection du data poisoning en apprentissage automatique

## Résumé


Ce projet simule cinq formes de data poisoning sur le jeu UCI Bank Marketing (45 211 observations), mesure leur effet sur une régression logistique (LR) et une forêt aléatoire (RF), compare quatre détecteurs et teste un nettoyage automatique.

Le retournement ciblé d'étiquettes (P2) est de loin l'attaque la plus dangereuse : à 10 % de lignes empoisonnées, le F1 passe de 0,453 à 0,003 (LR) et de 0,485 à 0,000 (RF). Aucun détecteur ne couvre toutes les attaques. Le nettoyage ne restaure vraiment la performance que pour P2 à faible taux. Une grande partie des gains de F1 après nettoyage vient d'un effet de seuil : les résultats doivent être comparés à un contrôle (même nettoyage sur données propres).

## 1. Objectif

Un attaquant qui modifie une faible part des données d'entraînement peut dégrader un modèle. Le rapport répond à trois questions :

1. Dans quelle mesure chaque type de poisoning dégrade-t-il le modèle, et quelles méthodes détectent les lignes contaminées ?
2. Retirer les lignes suspectes restaure-t-il la performance ?
3. À partir de quel taux chaque attaque affecte-t-elle le modèle, lesquelles sont les plus difficiles à détecter, et quand le nettoyage récupère-t-il vraiment la performance ?

![Figure 1 : architecture expérimentale](results/figures/fig1_architecture.png)

## 2. Données et protocole

- **Données :** 45 211 observations, 7 variables numériques, 9 catégorielles, cible binaire avec 11,7 % de « oui » (un modèle qui répond toujours « non » a 88,3 % d'accuracy : on utilise F1, balanced accuracy et ROC-AUC).
- **Découpage :** stratifié, 70 % entraînement (31 647 lignes), 15 % validation, 15 % test, `random_state=42`. Le poison n'est appliqué qu'à l'entraînement ; validation et test restent propres.
- **Prétraitement :** ajusté sur l'entraînement seulement (valeurs manquantes → « unknown », `OneHotEncoder`, `StandardScaler`, 51 colonnes).
- **Répétitions :** trois graines (0, 1, 2), résultats en moyenne ± écart-type.

| Modèle | F1 (test propre) | ROC-AUC |
| --- | --- | --- |
| Régression logistique | 0,453 ± 0,000 | 0,903 |
| Forêt aléatoire | 0,485 ± 0,011 | 0,923 |

La LR est déterministe et le découpage est fixe, d'où l'écart-type nul. Le F1 de 0,481 de la RF dans `baseline.csv` est une exécution unique ; 0,485 est la moyenne des trois graines.


## 3. Attaques simulées

La fonction `generate_poison(X, y, poison_type, poison_rate, random_seed)` renvoie les données modifiées et `is_poisoned`, qui indique exactement quelles lignes ont été touchées.

| Code | Attaque | Principe | Taux |
| --- | --- | --- | --- |
| P1 | Label flip aléatoire | Inversion de l'étiquette de lignes tirées au hasard | 1, 5, 10, 20 % |
| P2 | Label flip ciblé | Seules des étiquettes « oui » passent à « non » | 1, 5, 10, 20 % |
| P3 | Bruit numérique | Bruit gaussien d'un écart-type sur les 7 colonnes numériques | 1, 5, 10, 20 % |
| P3\_cat | Corruption catégorielle | 3 colonnes catégorielles reçoivent une autre modalité existante | 1, 5, 10, 20 % |
| P4 | Injection | Lignes dupliquées, bruitées et ajoutées | +1, 5, 10 % |

Le taux de P2 se compte en lignes du jeu entier : 10 % (3 164 lignes) revient à retourner environ 85 % des « oui ». À 20 %, il ne reste qu'une classe, et ces configurations sont ignorées.

## 4. Détection et nettoyage

Chaque détecteur donne un score de suspicion par ligne :

- **Z-score** : plus grande valeur absolue du z-score sur les colonnes numériques.
- **Isolation Forest** : 200 arbres sur les 51 colonnes encodées.
- **Cohérence des labels** : 1 − probabilité de l'étiquette observée, avec des probabilités out-of-fold (validation croisée à 5 plis).
- **Cleanlab** : score de qualité d'étiquette sur les mêmes probabilités.
- **Score combiné** : moyenne des rangs en pourcentile des quatre scores.

La détection est évaluée avec `is_poisoned` (PR-AUC, ROC-AUC, précision, rappel, F1 sur les 10 % de lignes les plus suspectes) et le **lift** (PR-AUC divisée par la part de poison, soit le gain par rapport au hasard).

Le nettoyage retire les 10 % de lignes les plus suspectes (Cleanlab ou z-score), réentraîne et évalue sur le test propre. Une expérience de **contrôle** applique le même nettoyage à des données propres, pour séparer l'effet du simple retrait de lignes de l'effet du retrait du poison.

## 5. Résultats

### 5.1 Impact du poisoning

F1 sur le test propre, moyenne de 3 graines (référence : LR 0,453, RF 0,485).

| Attaque | Modèle | 1 % | 5 % | 10 % | 20 % |
| --- | --- | --- | --- | --- | --- |
| P1 | LR | 0,446 | 0,439 | 0,432 | 0,406 |
| P1 | RF | 0,490 | 0,486 | 0,492 | 0,473 |
| P2 | LR | 0,420 | 0,171 | 0,003 | non défini |
| P2 | RF | 0,433 | 0,089 | 0,000 | non défini |
| P3 | LR | 0,448 | 0,448 | 0,442 | 0,431 |
| P3 | RF | 0,486 | 0,482 | 0,481 | 0,483 |
| P3\_cat | LR | 0,447 | 0,442 | 0,434 | 0,410 |
| P3\_cat | RF | 0,494 | 0,475 | 0,468 | 0,457 |
| P4 | LR | 0,450 | 0,445 | 0,443 | non testé |
| P4 | RF | 0,489 | 0,481 | 0,477 | non testé |

![Figure 2 : F1 selon le type et le taux de poison](results/figures/fig2_performance_f1.png)

P2 est le seul poison qui fait s'effondrer le F1 au seuil de décision de 0,5. P3\_cat est la seule attaque sur les variables avec un effet net et régulier (−0,043 pour la LR à 20 %). P3 et P4 restent proches de la référence : le bruit choisi est probablement trop faible pour être une attaque sérieuse. La RF résiste mieux que la LR.
Pour P2 à 10 %, le ROC-AUC baisse peu (0,903 → 0,881 pour la LR, 0,923 → 0,874 pour la RF) : le modèle classe encore plutôt bien, mais ne prédit plus « oui » au seuil de 0,5.

### 5.2 Détection

ROC-AUC (et lift) à 10 % de poison, moyenne de 3 graines. Hasard = 0,50 (lift 1).

| Attaque | Z-score | Isolation Forest | Cohérence | Cleanlab |
| --- | --- | --- | --- | --- |
| P1 | 0,503 (1,0×) | 0,498 (1,0×) | **0,968 (8,1×)** | 0,879 (3,8×) |
| P2 | 0,697 (1,8×) | 0,641 (1,5×) | 0,860 (3,5×) | **0,871 (4,6×)** |
| P3 | **0,757 (1,9×)** | 0,655 (1,5×) | 0,499 (1,1×) | 0,499 (1,1×) |
| P3\_cat | 0,503 (1,0×) | **0,865 (4,8×)** | 0,557 (1,2×) | 0,563 (1,3×) |
| P4 | **0,745 (1,9×)** | 0,650 (1,5×) | 0,499 (1,1×) | 0,502 (1,1×) |

![Figure 3 : comparaison des détecteurs](results/figures/fig3_detector_comparison.png)

![Figure 4 : courbes précision-rappel](results/figures/fig4_pr_curves.png)

Chaque détecteur ne voit qu'une famille d'attaques. La cohérence est meilleure que Cleanlab sur P1, Cleanlab l'emporte sur P2, le z-score voit P3 et P4, et Isolation Forest est le seul à voir P3\_cat. P3 et P4 sont les plus difficiles à détecter (le meilleur détecteur ne fait que 1,9 fois mieux que le hasard).

**Score combiné :** il ne dépasse le meilleur détecteur isolé sur aucune attaque (figure 3). Il reste au-dessus du hasard partout, mais il est en dessous du détecteur adapté : sur P1, son ROC-AUC est de 0,82 contre 0,97 pour la cohérence. Il n'apporte donc pas de gain dans nos expériences.

### 5.3 Nettoyage et récupération

F1 après nettoyage Cleanlab, à comparer au **contrôle** (LR 0,557, RF 0,555).

| Attaque | Taux | F1 empoisonné (RF / LR) | F1 nettoyé (RF / LR) | Précision / rappel du retrait |
| --- | --- | --- | --- | --- |
| P1 | 10 % | 0,492 / 0,432 | 0,581 / 0,563 | 0,491 / 0,491 |
| P2 | 1 % | 0,433 / 0,420 | 0,551 / 0,551 | 0,057 / 0,575 |
| P2 | 5 % | 0,089 / 0,171 | 0,496 / 0,519 | 0,256 / 0,511 |
| P2 | 10 % | 0,000 / 0,003 | 0,264 / 0,412 | 0,475 / 0,475 |
| P3 | 20 % | 0,483 / 0,431 | 0,548 / 0,553 | 0,246 / 0,123 |
| P3\_cat | 20 % | 0,457 / 0,410 | 0,551 / 0,549 | 0,267 / 0,134 |
| P4 | 10 % | 0,477 / 0,443 | 0,554 / 0,555 | 0,120 / 0,133 |

![Figure 5 : nettoyage, forêt aléatoire](results/figures/fig5_mitigation_random_forest.png)

![Figure 5 : nettoyage, régression logistique](results/figures/fig5_mitigation_logistic_regression.png)

Seul P2 est réellement récupéré : environ 100 % du F1 de contrôle à 1 %, 89 % (RF) et 93 % (LR) à 5 %, mais seulement 48 % et 74 % à 10 %. Le z-score ne restaure rien sur P2 et modifie même le F1 sur données propres : il ne doit jamais servir seul de nettoyeur.

Pour P3, P3\_cat et P4, le F1 revient au niveau du contrôle alors qu'au plus 13 % du poison a été retiré : le F1 seul ne prouve pas que le poison est retiré.

### 5.4 Effet de seuil

Retirer 10 % des lignes d'un jeu **propre** fait déjà passer le F1 de 0,453 à 0,557 (LR) et de 0,485 à 0,555 (RF).

| Modèle | Scénario | « oui » prédits (réel : 11,7 %) | Rappel | Précision | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| LR | propre | 6,3 % | 0,349 | 0,646 | 0,453 | 0,903 |
| LR | propre + nettoyage | 11,9 % | 0,562 | 0,552 | 0,557 | 0,904 |
| RF | propre | 6,9 % | 0,385 | 0,653 | 0,485 | 0,923 |
| RF | propre + nettoyage | 10,9 % | 0,535 | 0,576 | 0,555 | 0,897 |

Avant nettoyage, les modèles prédisent « oui » deux fois moins souvent que la réalité. Après, la fréquence prédite rejoint la fréquence réelle : le rappel monte, la précision baisse et le ROC-AUC ne s'améliore pas. Le modèle change de point de fonctionnement, il ne classe pas mieux.

## 6. Réponse aux questions

**Question 1 :** Les attaques sur les étiquettes sont les plus nuisibles. P2 (« yes » passés à « no ») fait tomber le F1 à presque 0 dès 10 % de poison (LR 0,003, RF 0,000). P1 (étiquettes inversées au hasard) fait baisser le F1 de la régression logistique de 0,021 à 10 % et de 0,047 à 20 %, mais presque pas celui de la forêt aléatoire. Les attaques sur les variables font peu de dégâts : P3_cat fait baisser le F1 de 0,043 (LR) et 0,028 (RF) à 20 %, P3 et P4 presque rien.

Pour détecter les lignes contaminées, aucune méthode ne marche sur tout. La cohérence des labels est la meilleure sur P1 (ROC-AUC 0,968), Cleanlab sur P2 (0,871), Isolation Forest sur P3_cat (0,865), et le z-score sur P3 (0,757) et P4 (0,745). Chaque détecteur est proche du hasard sur les attaques qu'il ne voit pas.


**Question 2 :** Retirer les lignes suspectes ne restaure la performance que si le détecteur est adapté à l'attaque et si le taux reste modéré. Seul P2 est récupéré : environ 100 % du F1 de contrôle à 1 %, 93 % (LR) et 89 % (RF) à 5 %, mais seulement 74 % et 48 % à 10 %. Pour P1, P3, P3_cat et P4, le F1 monte aussi, mais autant sur données propres : c'est l'effet de seuil, pas une récupération.

**Question 3 :** Taux à partir duquel le F1 baisse de plus de 0,02 par rapport à la référence propre :
 
| Attaque | Régression logistique | Forêt aléatoire |
| --- | --- | --- |
| P1 | 10 % | jamais |
| P2 | 1 % | 1 % |
| P3 | 20 % | jamais |
| P3\_cat | 20 % | 20 % |
| P4 | jamais | jamais |

Les plus difficiles à détecter sont P3 et P4, mais ils sont moins nuisibles que P2, car elle modifie les étiquettes des données (elle passe des « yes » à « no »), ce qui retire pratiquement tous les exemples de la classe positive. Le poison le plus dangereux n'est pas le plus difficile à détecter.

Pour que le nettoyage récupère vraiment la performance, il faut (a) une attaque sur les étiquettes, (b) un détecteur qui la voit (Cleanlab ou cohérence), (c) un taux assez bas pour que le retrait de 10 % des lignes en capte l'essentiel, et (d) une comparaison avec le contrôle sur données propres. Ces conditions sont réunies pour P2 à 1 % et 5 %, mais plus à 10 %.

## 7. Limites

- **Seuil de retrait fixe (10 %)** : il plafonne la précision à bas taux et le rappel à 20 %.
- **Attaques sur variables peu intenses** (un écart-type, une seule variante catégorielle).
- **Détecteurs entraînés sur des données déjà empoisonnées**, ce qui réduit leur efficacité à fort taux.
- **Nettoyeurs testés :** seuls Cleanlab et le z-score. Isolation Forest et la cohérence ne l'ont pas été.
- **Variabilité sous-estimée :** découpage fixé et trois graines seulement.
- **Un seul jeu de données et un seuil de décision de 0,5.** Fashion-MNIST n'a pas été réalisé. La variable `duration` est conservée car l'étude porte sur le poisoning, pas sur un modèle déployable.

## 8. Conclusion

Le data poisoning n'est pas une menace uniforme. Sur Bank Marketing, un retournement ciblé d'étiquettes fait s'effondrer le F1 dès quelques pour cent de lignes, alors que du bruit numérique, l'injection ou une corruption de modalités font des dégâts faibles à modérés. Les défenses doivent être adaptées à l'attaque, et la récupération par nettoyage doit être jugée par rapport à un contrôle sur données propres. Avec ce contrôle, seul le retournement ciblé à faible taux (1 à 5 %) est largement récupéré, grâce à Cleanlab.

## 9. Utilisation d'outils d'IA

J'ai utilisé l'assistant d'IA Claude comme aide pendant le projet : explication de mon code et de concepts (ROC-AUC, effet de seuil), relecture du README et du rapport, premier jet du rapport et de la présentation que j'ai ensuite modifiés et vérifiés,  écriture des tests automatiques (`tests/test_poison.py`), et écriture du code pour les tableaux et les images.

J'ai lancé moi-même toutes les expériences. Les chiffres du rapport viennent des fichiers de `results/csv/`, que j'ai comparés aux tableaux. 