"""Partie 2, données : les jeux d'entraînement où la classe rare est réduite à N_RARE images.

Seul l'entraînement change : la validation et le test restent ceux du découpage commun, avec toutes leurs images
de la classe rare, sinon on ne pourrait plus mesurer ce que le système vaut sur ce défaut.

Deux jeux YOLO sont construits dans donnees/ (non versionné, reconstruit en quelques secondes) :
- « rare15 » : les 1 080 images d'entraînement, moins toutes celles qui contiennent le défaut rare, sauf les
  N_RARE gardées (voir commun.garder_entrainement_reduit) ;
- « rare15_surech » : le même, avec chacune des N_RARE images recopiée FACTEUR fois, pour que la classe rare
  pèse autant que les autres dans chaque époque (180 images par type). Ultralytics applique ses augmentations
  (mosaïque, retournements, couleurs) à chaque copie, qui sont donc toutes différentes à l'entraînement.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import commun as c

FACTEUR_SURECH = 12  # 15 x 12 = 180, autant que les autres types dans l'entraînement complet


def preparer_jeu(variante: str) -> Path:
    """Crée (une fois) le jeu YOLO de la variante et renvoie son fichier de configuration."""
    assert variante in ("rare15", "rare15_surech")
    dossier = c.tp.DONNEES / f"neu-yolo-{variante}"
    config = dossier / "config.yaml"
    if config.exists():
        return config
    c.preparer_neu_yolo()
    gardees = set(c.images_rares_gardees())
    copies = FACTEUR_SURECH if variante.endswith("surech") else 1
    (dossier / "images" / "train").mkdir(parents=True, exist_ok=True)
    (dossier / "labels" / "train").mkdir(parents=True, exist_ok=True)
    for image in c.images_neu("train"):
        if not c.garder_entrainement_reduit(image, gardees):
            continue  # image contenant le défaut rare, retirée de l'entraînement
        rare = image.stem in gardees
        etiquette = c.DOSSIER_NEU_YOLO / "labels" / "train" / f"{image.stem}.txt"
        for k in range(copies if rare else 1):
            nom = image.stem if k == 0 else f"{image.stem}_copie{k}"
            shutil.copy(image, dossier / "images" / "train" / f"{nom}{image.suffix}")
            shutil.copy(etiquette, dossier / "labels" / "train" / f"{nom}.txt")
    # Validation et test : ceux du jeu commun, inchangés (chemins absolus).
    noms = "\n".join(f"  {i}: {n}" for i, n in enumerate(c.NEU_CLASSES))
    config.write_text(f'path: "{dossier.as_posix()}"\ntrain: images/train\n'
                      f'val: "{(c.DOSSIER_NEU_YOLO / "images" / "val").as_posix()}"\n'
                      f'test: "{(c.DOSSIER_NEU_YOLO / "images" / "test").as_posix()}"\nnames:\n{noms}\n',
                      encoding="utf-8")
    return config


if __name__ == "__main__":
    # Lancé seul : prépare les deux jeux et entraîne les deux détecteurs (environ 35 min sur CPU).
    for v in ("rare15", "rare15_surech"):
        cfg = preparer_jeu(v)
        n = len(list((cfg.parent / "images" / "train").iterdir()))
        c.journal(f"{v} : {n} images d'entraînement")
        c.entrainer_yolo(cfg, f"yolo_{v}")
