# Projet Usine 4.0 : le pipeline

Le sujet est dans [`SUJET.md`](SUJET.md), le rapport pour la direction de l'usine dans [`rapport.pdf`](rapport.pdf).

## Relancer tout

Depuis la racine du dépôt, après `uv sync`, avec NEU-DET décompressé dans `donnees/NEU/` (README du cours,
section Données). SKAB se télécharge tout seul au premier lancement.

```bash
uv run python projet/pipeline.py            # environ 3 min sur un PC de bureau sans GPU (mesuré : 2,3 min)
uv run python projet/pipeline.py --chrono   # remesure aussi les temps de traitement par image (+1 min)
```

Le pipeline va des données jusqu'aux résultats sur le test, pour les trois parties, sans rien réentraîner : il
recharge les poids et les grilles de réglage de `sauvegardes/`. Il écrit :

| Fichier | Contenu |
|---|---|
| `resultats/inspection.json` | partie 1 : référence et YOLOv8n, seuil, découpage, résolution, robustesse, test global et par type |
| `resultats/defauts_rares.json` | partie 2 : les 9 systèmes (A à I) sur la validation et sur le test, réglages, solution retenue |
| `resultats/maintenance.json` | partie 3 : grille et seuils (validation), test global et expérience par expérience, capteurs |
| `resultats/figures/` | les figures du rapport |
| `resultats/duree_pipeline.txt` | la durée de la dernière exécution |

## Organisation du code

| Fichier | Rôle |
|---|---|
| `pipeline.py` | point d'entrée : enchaîne les trois parties |
| `commun.py` | chemins, hypothèses de coût, découpage NEU-DET, mesure des détections, entraînement de YOLO |
| `inspection.py` | partie 1, inspection des tôles |
| `defauts_rares_donnees.py`, `defauts_rares.py` | partie 2, défauts rares : jeux réduits, puis comparaison des solutions |
| `maintenance.py` | partie 3, maintenance des pompes (SKAB) |
| `figures.py` | figures du rapport |

## Les sauvegardes et les entraînements

Supprimer un fichier de `sauvegardes/` fait refaire le calcul correspondant au lancement suivant : le code
d'entraînement est dans le pipeline.

| Sauvegarde | Ce qu'elle évite | Durée pour la refaire (CPU) |
|---|---|---|
| `yolo_complet.pt` | YOLOv8n fine-tuné sur l'entraînement complet (20 époques, 320 px) | environ 18 min |
| `yolo_rare15.pt`, `yolo_rare15_surech.pt` | les deux détecteurs de la partie 2 | environ 17 min chacun |
| `reference_localisation_grille.json` | les 320 réglages de la localisation classique | quelques minutes |
| `skab_ae_*.pt`, `skab_grille_validation.json` | les 12 autoencodeurs et la grille SKAB | environ 3 min |
| `cadence.json` | les temps par image (dépendent de la machine) | 1 min, avec `--chrono` |

Les deux détecteurs de la partie 2 peuvent aussi être entraînés seuls : `uv run python projet/defauts_rares_donnees.py`.

## Découpage des données

- NEU-DET : un seul découpage pour tout le projet, `tp.decoupage_neu()` (100 images de test et 20 de validation
  par type, le reste en entraînement), pour la classification comme pour la détection.
- Partie 2 : seul l'entraînement est réduit (15 images contenant une inclusion, toutes les autres images qui en
  contiennent sont retirées) ; validation et test inchangés.
- SKAB : découpage par expérience (rang dans le groupe : `r % 4 == 3` test, `r % 4 == 1` validation).

Dans les trois parties, tous les choix sont faits sur la validation ; dans le
pipeline, le test n'est lu qu'à la dernière étape. Il avait déjà été mesuré avec des versions antérieures du projet :
voir la partie 2 du rapport.
