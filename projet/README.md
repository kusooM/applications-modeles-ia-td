# Projet Usine 4.0

Le sujet, l'organisation et la notation sont dans [`SUJET.md`](SUJET.md).

## Ordre de lancement des notebooks

Depuis la racine du dépôt, après `uv sync`, avec NEU-DET décompressé dans `donnees/NEU/` :

1. `brique1_classification.py` : type de défaut (baseline HOG + LBP + SVM, feature extraction et fine-tuning
   d'EfficientNet-B0), comparaison sur la validation uniquement. `uv run marimo edit projet/brique1_classification.py`

Les résultats du fine-tuning et les poids du meilleur modèle sont sauvegardés dans `resultats_brique1/` :
le notebook les recharge au lieu de réentraîner (supprimez le dossier pour tout refaire). Les copies avec
sorties sont dans `__marimo__/`.

`brique_modele.py` est le gabarit fourni pour démarrer une nouvelle brique.
