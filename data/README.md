# Données

Les fichiers de données ne sont **pas versionnés** (environ 12 Go). Placez-les dans ce dossier.

## Option 1 – Compétition Kaggle (utilisée pour les résultats du README)
```bash
pip install kaggle          # nécessite ~/.kaggle/kaggle.json (clé API Kaggle)
kaggle competitions download -c otto-recommender-system -p data/
unzip data/otto-recommender-system.zip -d data/
```
Fichiers obtenus : `train.jsonl`, `test.jsonl`.

## Option 2 – Dataset public OTTO
```bash
kaggle datasets download -d otto/recsys-dataset -p data/ --unzip
```
Fichiers obtenus : `otto-recsys-train.jsonl`, `otto-recsys-test.jsonl`.

Le code détecte automatiquement les deux variantes : il cherche un fichier `*.jsonl` contenant `train` ou `test` dans son nom,
et convertit les timestamps en millisecondes en secondes.

## Format
Une session par ligne :
```json
{"session": 0, "events": [{"aid": 1517085, "ts": 1659304800, "type": "clicks"}, {"aid": 1563459, "ts": 1659304904, "type": "carts"}]}
```
`type` ∈ {`clicks`, `carts`, `orders`}.
