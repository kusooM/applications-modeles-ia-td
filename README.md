# Projet Usine 4.0

Application au deep learning, ING3 option IA, CY Tech. Enseignant : Franklin Brasa.

Étude d'un système d'inspection des tôles (NEU-DET), du traitement des défauts rares, et d'un système de
surveillance des pompes (SKAB), avec une recommandation pour l'usine : [`projet/rapport.pdf`](projet/rapport.pdf).

## Membres

| Membre | Rôle dans le projet | Dossier des TD |
|---|---|---|
| Salim Oueslati | évaluation des modèles, rapport, dépôt Git (push) | [`salim_oueslati/`](salim_oueslati/) |
| Youssef El Haiti | entraînement des modèles | `youssef_el_haiti/` (TD pas encore déposés) |
| Omar Afdali | entraînement des modèles | `omar_afdali/` (TD pas encore déposés) |

## Installation (une fois)

1. Installer [uv](https://docs.astral.sh/uv/) (voir le README du cours), puis, à la racine du dépôt :

   ```bash
   uv sync
   ```

2. Télécharger NEU-DET sur Kaggle et le décompresser dans `donnees/NEU/` (README du cours, section Données).
   SKAB se télécharge tout seul au premier lancement.

## Tout relancer

```bash
uv run python projet/pipeline.py
```

Durée mesurée : **2,3 minutes** sur un PC de bureau sans GPU (Intel Core i5-12400F, Windows 11), à partir des
sauvegardes de `projet/sauvegardes/`. La commande va des données jusqu'aux résultats sur le test pour les trois
parties. Sans les sauvegardes, les entraînements sont refaits par le même code (environ 1 heure sur CPU, détail
dans [`projet/README.md`](projet/README.md)).

## Où sont les résultats

- `projet/resultats/inspection.json`, `defauts_rares.json`, `maintenance.json` : tous les chiffres, validation et test ;
- `projet/resultats/figures/` : les figures du rapport ;
- `projet/rapport.pdf` : le rapport pour la direction (source : `projet/rapport/rapport.html`) ;
- `prenom_nom/` : les TD de chaque membre, avec leur copie `.html` dans `__marimo__/`.

## Usage des outils d'IA

Nous avons utilisé Claude (Anthropic), un assistant d'IA, pour une part importante de ce rendu :

- **Projet** : Claude a écrit une grande partie du code du pipeline (`projet/`), une première version du rapport et
  sa version LaTeX, ainsi qu'une grande partie des README. Le pipeline reprend la logique de nos briques de novembre ;
  Claude a aussi participé à la brique 1.
- **TD de Salim Oueslati** : Claude a complété le code et rédigé les réponses des TD 5, 5a et 5b, et a participé au TD 1.
- **Chiffres** : tous les résultats viennent de l'exécution du code du dépôt.
