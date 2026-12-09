# OTTO – Système de recommandation multi-objectifs

Recommandation de produits e-commerce sur les données de la compétition Kaggle
[**OTTO – Multi-Objective Recommender System**](https://www.kaggle.com/competitions/otto-recommender-system).
Pour chaque session utilisateur, le modèle prédit les **20 produits** les plus probables pour
trois objectifs : le prochain **click**, les ajouts au panier (**carts**) et les commandes (**orders**).

**Approche :** matrices de **co-visitation** + **re-ranking** heuristique, implémentées avec **Polars**.
Pas de GPU, pas de deep learning : tout le pipeline tourne en **moins de 2 minutes** sur un CPU Kaggle.

## Résultats

Entraînement sur **1 000 000 sessions** (8,2 M événements), évaluation sur **10 000 sessions**.

| Modèle | Recall@20 clicks | Recall@20 carts | Recall@20 orders | **Score OTTO** |
|---|---:|---:|---:|---:|
| Baseline (historique de la session + produits populaires) | 0.2497 | 0.3198 | 0.5652 | 0.4600 |
| **Co-visitation + re-ranking** | **0.4272** | **0.3955** | **0.6348** | **0.5423** |

> Score OTTO = `0.10 × R@20(clicks) + 0.30 × R@20(carts) + 0.60 × R@20(orders)`

Les co-visitations apportent **+8,2 points** de score (**+18 %** en relatif). Le gain le plus fort concerne les
**clicks** (+71 %) : le prochain click est souvent un produit encore jamais vu dans la session, que seule la
co-visitation peut proposer.

![Modèle vs baseline](figures/01_modele_vs_baseline.png)

### Recall@k

![Recall@k](figures/02_recall_at_k.png)

- **orders** atteint 50 % dès la 1re proposition : on commande surtout des produits déjà consultés dans la session.
- **clicks** progresse régulièrement avec k : les co-visitations élargissent bien la liste des candidats.
- **carts** baisse un peu entre k = 1 et k = 5. C'est un effet de la métrique : le dénominateur `min(k, nb de vrais carts)`
  augmente avec k pour les sessions qui ajoutent plusieurs produits au panier.

### Performance selon la longueur de l'historique

![Recall par longueur d'historique](figures/03_recall_par_longueur_historique.png)

Près de la moitié des sessions d'évaluation n'ont **qu'un seul événement** d'historique. Le recall des **carts** diminue
quand l'historique s'allonge (55 % → 21 %) : plus la session contient de produits différents, plus il est difficile de deviner
lesquels seront ajoutés au panier. Un **modèle de ranking** appris (voir *Pistes d'amélioration*) vise précisément ce cas.

### Exploration des données

![Exploration des données](figures/04_exploration_donnees.png)

- **88,8 %** de clicks, **8,5 %** de carts, **2,7 %** d'orders : les objectifs les plus importants sont aussi les plus rares.
- Sessions courtes : **médiane de 4 événements**, avec une longue traîne jusqu'à plusieurs centaines.
- **866 592 produits** distincts, et le **top 1 %** concentre **30 %** des événements.

## Méthode

### 1. Données
- Lecture des **1M sessions les plus récentes** du fichier `train.jsonl` (11 Go). Le script saute directement à la fin du fichier,
  sans tout parcourir, pour prendre la période la plus proche du test.
- Types compacts (`int32` / `int8`) et timestamps convertis en secondes.

### 2. Jeu d'évaluation (sans fuite de données)
10 000 sessions du fichier **test**, postérieur au train, ayant au moins 2 événements. Chaque session est **coupée à un point aléatoire** :
- **entrée** : les événements avant la coupe ;
- **vérité terrain** : le prochain click, tous les carts et tous les orders après la coupe.

### 3. Matrices de co-visitation
Pour chaque paire de produits apparus dans la même session (30 derniers événements), on accumule un poids :

| Matrice | Paires gardées | Poids | Sert à prédire |
|---|---|---|---|
| `clicks` | écart < 24 h | croissant avec le temps (récence) | clicks |
| `carts_orders` | écart < 24 h | type du 2e produit : click = 1, cart = 6, order = 3 | carts / orders |
| `buy2buy` | carts et orders uniquement, écart < 14 jours | 1 | carts / orders |

On garde les 20 meilleurs voisins par produit. Le calcul se fait par paquets de 100k sessions (auto-jointure Polars) pour limiter la mémoire.

### 4. Re-ranking
- **Session longue (≥ 20 produits distincts)** : score = poids de récence × poids du type d'événement, plus un bonus `buy2buy` pour les achats.
- **Session courte** : les produits de la session (du plus récent au plus ancien), puis les candidats les plus fréquents dans
  les co-visitations, et enfin les produits les plus populaires pour compléter à 20.

## Structure du dépôt

```
otto-recommender-system/
├── notebooks/
│   └── otto_covisitation.ipynb   # notebook Kaggle complet, avec les sorties
├── src/otto_reco/
│   ├── data.py                   # chargement rapide JSONL + jeu d'évaluation
│   ├── covisitation.py           # matrices de co-visitation (Polars)
│   ├── rerank.py                 # génération et re-ranking des candidats
│   ├── metrics.py                # métrique officielle OTTO
│   └── plots.py                  # figures
├── run.py                        # pipeline complet en ligne de commande
├── figures/                      # graphiques du README
├── results/metrics.json          # scores et temps d'exécution
├── data/README.md                # comment obtenir les données
└── requirements.txt
```

## Utilisation

### Sur Kaggle (recommandé)
1. Ouvrir `notebooks/otto_covisitation.ipynb` dans un nouveau notebook Kaggle.
2. **Add Input** → compétition `otto-recommender-system` (ou dataset `otto/recsys-dataset`).
3. **Run All**. Les réglages sont dans la première cellule (`N_TRAIN_SESSIONS`, `N_TEST_SESSIONS`, `TRAIN_FROM_END`, `SEED`).

### En local
```bash
git clone https://github.com/<votre-utilisateur>/otto-recommender-system.git
cd otto-recommender-system
pip install -r requirements.txt

# télécharger les données dans data/ (voir data/README.md), puis :
python run.py --data-dir data --n-train 1000000 --n-test 10000
```

Options utiles : `--n-train 3000000` (plus de données, meilleur score), `--from-start` (début du train au lieu de la fin),
`--no-plots`. Les scores sont écrits dans `results/metrics_run.json` et les figures dans `figures/`.

Testé sur un notebook Kaggle CPU (30 Go de RAM) avec 1M sessions.

### Temps d'exécution (CPU Kaggle, 1M sessions)

| Étape | Temps |
|---|---:|
| Chargement du train | 37 s |
| Co-visitation `clicks` | 23 s |
| Co-visitation `carts_orders` | 22 s |
| Co-visitation `buy2buy` | 1 s |
| Prédiction + évaluation (10k sessions) | < 1 s |

## Pistes d'amélioration
- **Plus de données** : construire les co-visitations sur les 12,9 M sessions du train.
- **Plus de candidats** : garder 40 à 50 voisins par produit, puis re-classer.
- **Modèle de ranking** : calculer des features par couple (session, candidat), comme les poids de co-visitation, la récence et la popularité,
  puis entraîner un **LightGBM LambdaRank** ou un **XGBoost ranker**. C'est l'approche des meilleures solutions de la compétition.
- **Embeddings** : Word2Vec sur les séquences de produits pour générer des candidats complémentaires.

## Technologies
Python · Polars · NumPy · pandas · Matplotlib · Jupyter / Kaggle Notebooks

## Licence
MIT – voir [LICENSE](LICENSE). Les données appartiennent à OTTO et sont soumises aux règles de la compétition Kaggle.
