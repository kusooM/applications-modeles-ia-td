# Projet Usine 4.0

Le sujet, l'organisation et la notation sont dans [`SUJET.md`](SUJET.md). Le rapport pour la direction de l'usine
est [`rapport.pdf`](rapport.pdf) (source : [`rapport.html`](rapport.html)).

## Ordre de lancement des notebooks

Depuis la racine du dépôt, après `uv sync`, avec NEU-DET décompressé dans `donnees/NEU/` (README du dépôt,
section Données). SKAB se télécharge tout seul au premier lancement de la brique 3.

| Ordre | Notebook | Contenu | Durée avec les sauvegardes |
|---|---|---|---|
| 1 | `brique1_classification.py` | Type de défaut : baseline HOG + LBP + SVM, feature extraction et fine-tuning d'EfficientNet-B0, sur la validation | environ 2 min |
| 2 | `brique2_localisation.py` | Localisation : baseline par écart au fond local, YOLOv8n fine-tuné, seuil choisi par le coût, sur la validation | environ 2 min |
| 3 | `brique3_maintenance.py` | Volet au choix, maintenance des pompes (SKAB) : références classiques et autoencodeurs, seuil par le coût, puis **test** | environ 2 min |
| 4 | `brique4_systeme.py` | Système complet : choix sur la validation, cadence sur CPU, optimisation, robustesse, **mesure unique sur le test**, plan de suivi | environ 2 min |

Lancer un notebook : `uv run marimo edit projet/brique1_classification.py` (et ainsi de suite). Pour tout
relancer sans interface et régénérer les copies avec sorties :

```bash
uv run marimo export html projet/brique1_classification.py -o projet/__marimo__/brique1_classification.html
uv run marimo export html projet/brique2_localisation.py -o projet/__marimo__/brique2_localisation.html
uv run marimo export html projet/brique3_maintenance.py -o projet/__marimo__/brique3_maintenance.html
uv run marimo export html projet/brique4_systeme.py -o projet/__marimo__/brique4_systeme.html
```

Le bouton d'entraînement de YOLO (brique 2) n'est utile que si ses poids sont absents.

## Ce qui est sauvegardé

Les poids des modèles retenus et les résultats des calculs longs sont dans `resultats_brique1/` à
`resultats_brique4/`. Les notebooks les rechargent au lieu de réentraîner ou de remesurer ; supprimez un fichier
pour refaire le calcul correspondant :

- `resultats_brique1/finetune_meilleur.pt` : EfficientNet-B0 fine-tuné (environ 3 min pour tout refaire) ;
- `resultats_brique2/yolo_neu_20ep.pt` : YOLOv8n fine-tuné, 20 époques (18 min sur CPU) ; grille de la baseline ;
- `resultats_brique3/ae_*.pt` : les 6 autoencodeurs SKAB (environ 1 min) ; grille des références ;
- `resultats_brique4/optimisations_validation.json` : temps de traitement mesurés (environ 1 min pour remesurer) ;
  `yolo_neu_20ep_320.torchscript` : modèle exporté.

## Découpage des données

- NEU-DET : un seul découpage pour tout le projet, `tp.decoupage_neu()` (100 images de test et 20 de validation
  par type, le reste en entraînement). Le test n'est lu que dans la section 7 de la brique 4.
- SKAB : découpage par expérience (brique 3, section 1) ; le test n'est lu que dans la section 7 de la brique 3.

Les copies avec sorties sont dans `__marimo__/`. `brique_modele.py` est le gabarit fourni.
