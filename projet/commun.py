"""Éléments partagés par les trois parties du projet : chemins, hypothèses de coût, données NEU-DET, mesures.

Tout ce qui sert à comparer des méthodes (découpage, métrique, coût) est défini ici une seule fois, pour que
les méthodes comparées le soient sur les mêmes images et avec la même mesure.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

# outils/ (code fourni par le cours) est à la racine du dépôt, un niveau au-dessus de projet/.
PROJET = Path(__file__).resolve().parent
RACINE = PROJET.parent
sys.path.insert(0, str(RACINE / "outils"))
import tp_utils as tp  # noqa: E402

# Sauvegardes versionnées (poids retenus, résultats des calculs longs) et résultats produits par le pipeline.
SAUVEGARDES = PROJET / "sauvegardes"
RESULTATS = PROJET / "resultats"
FIGURES = RESULTATS / "figures"
for _d in (SAUVEGARDES, RESULTATS, FIGURES):
    _d.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------------------------------------------
# Hypothèses de coût (écrites par le groupe, à faire valider par l'usine). Tous les seuils en découlent.
# ----------------------------------------------------------------------------------------------------------------
# Tôles : un défaut non signalé (tôle défectueuse livrée, réclamation client) coûte autant que 10 fausses
# alertes (quelques secondes de vérification par l'opérateur chacune).
COUT_OUBLI_TOLE = 10
# Pompes : une panne non anticipée (arrêt de ligne et réparation, environ 10 000 euros) coûte autant que
# 50 fausses alertes (déplacement d'un technicien, environ 200 euros).
COUT_OUBLI_POMPE = 50

NEU_CLASSES = tp.NEU_CLASSES
# Type de défaut rendu rare dans la partie 2, et nombre d'images qu'on en garde dans l'entraînement.
CLASSE_RARE = "inclusion"
N_RARE = 15


def ecrire_json(nom: str, contenu) -> None:
    """Écrit un résultat dans projet/resultats/ (lisible, accents conservés)."""
    (RESULTATS / nom).write_text(json.dumps(contenu, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def lire_json(chemin: Path):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def journal(message: str) -> None:
    """Affiche une étape du pipeline avec l'heure, pour suivre sa durée."""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Données NEU-DET : un seul découpage pour tout le projet (tp.decoupage_neu : 100 test, 20 validation par type)
# ----------------------------------------------------------------------------------------------------------------
DOSSIER_NEU_YOLO = tp.DONNEES / "neu-yolo-commun"


def preparer_neu_yolo() -> Path:
    """Jeu NEU-DET au format YOLO, avec le découpage commun. Renvoie le fichier de configuration."""
    config = DOSSIER_NEU_YOLO / "config.yaml"
    if config.exists():
        return config
    return tp.voc_vers_yolo(tp.DONNEES / "NEU", DOSSIER_NEU_YOLO, NEU_CLASSES, parties=tp.decoupage_neu())


def images_neu(partie: str) -> list[Path]:
    return tp.lister_images(DOSSIER_NEU_YOLO, partie)


def type_image(classes) -> int:
    """Type d'une image : le type le plus fréquent parmi ses défauts annotés (quelques images en ont plusieurs)."""
    return int(np.bincount(np.asarray(classes, int), minlength=len(NEU_CLASSES)).argmax())


def verites_neu(images: list[Path]):
    """Pour chaque image : (boîtes annotées (n, 4), types (n,)), et le type de l'image."""
    verites = [tp.lire_annotations(p) for p in images]
    return verites, np.array([type_image(c) for _, c in verites])


def images_rares_gardees() -> list[str]:
    """Les N_RARE images de la classe rare gardées dans l'entraînement (noms sans extension).

    Ce sont les premières de l'ordre aléatoire fixé par tp.charger_neu (graine 0) : le même tirage pour tous les
    modèles de la partie 2, qu'ils soient classiques ou profonds.
    """
    tr, ytr, *_ = tp.charger_neu(n_train_par_classe=N_RARE, n_val_par_classe=20, n_test_par_classe=100)
    rare = NEU_CLASSES.index(CLASSE_RARE)
    return sorted(Path(p).stem for p, y in zip(tr, ytr) if y == rare)


def garder_entrainement_reduit(image: Path, gardees: set[str]) -> bool:
    """Règle de l'entraînement réduit (partie 2) : une image d'entraînement est retirée si elle contient au moins
    un défaut de la classe rare et n'est pas l'une des N_RARE images gardées. Le défaut rare apparaît aussi dans
    des images rangées sous d'autres types (49 images « patches », « scratches »... en contiennent) : les garder
    laisserait au modèle bien plus de N_RARE exemples. On ne retire pas seulement leurs boîtes rares, car le
    défaut resterait visible sur l'image, appris comme du fond."""
    if image.stem in gardees:
        return True
    _, classes = tp.lire_annotations(image)
    return not np.any(np.asarray(classes) == NEU_CLASSES.index(CLASSE_RARE))


# ----------------------------------------------------------------------------------------------------------------
# Mesure des détections (TD 2, recopiée) : une boîte est correcte si son IoU avec un défaut annoté atteint 0,3.
# Les contours des défauts sont flous (crazing, rolled-in scale) : un critère plus strict compterait comme
# manqués des défauts signalés au bon endroit mais découpés autrement que par l'annotateur.
# ----------------------------------------------------------------------------------------------------------------
SEUIL_IOU = 0.3


def iou(a, b) -> float:
    """IoU entre deux boîtes [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def compter(predictions, boites_vraies, classes_vraies):
    """Comptes sur une image. predictions : liste de (boîte, score, type).

    Appariement glouton par score décroissant : chaque défaut annoté ne peut être trouvé qu'une fois.
    Renvoie (vrais positifs, fausses alertes, liste des défauts oubliés (indices), liste des défauts trouvés avec
    le bon type (indices)).
    """
    libres = list(range(len(boites_vraies)))
    vrais, fausses, bons_types = 0, 0, []
    for boite, _, classe in sorted(predictions, key=lambda p: p[1], reverse=True):
        meilleur = max(((iou(boite, boites_vraies[j]), j) for j in libres), default=(0.0, None))
        if meilleur[1] is not None and meilleur[0] >= SEUIL_IOU:
            vrais += 1
            if int(classes_vraies[meilleur[1]]) == int(classe):
                bons_types.append(meilleur[1])
            libres.remove(meilleur[1])
        else:
            fausses += 1
    return vrais, fausses, libres, bons_types


def bilan(predictions_par_image, verites, y_image, classe: int | None = None) -> dict:
    """Toutes les mesures d'un système sur un ensemble d'images.

    classe : si donnée, le rappel n'est compté que sur les défauts annotés de ce type, et l'accuracy du type que
    sur les images de ce type (utile pour la classe rare). Les fausses alertes restent comptées sur toutes les
    images, car une fausse alerte coûte la même chose quel que soit le type de la tôle.
    Le coût vaut COUT_OUBLI_TOLE x oublis + fausses alertes ; un défaut trouvé mais mal nommé n'est pas un oubli
    (l'opérateur est appelé au bon endroit), il est suivi par le « rappel typé ».
    """
    vp = fp = fn = typ = 0
    for preds, (vb, vc) in zip(predictions_par_image, verites):
        _, f, oublis, bons = compter(preds, list(vb), vc)
        fp += f
        garder = np.ones(len(vc), bool) if classe is None else (np.asarray(vc) == classe)
        fn += int(sum(garder[j] for j in oublis))
        typ += int(sum(garder[j] for j in bons))
        vp += int(garder.sum()) - int(sum(garder[j] for j in oublis))
    # Type de l'image : celui de la boîte la plus sûre ; une image sans boîte n'a pas de type (comptée fausse).
    y_pred = np.array([max(p, key=lambda q: q[1])[2] if p else -1 for p in predictions_par_image])
    sel = np.ones(len(y_image), bool) if classe is None else (np.asarray(y_image) == classe)
    n_def = vp + fn
    sortie = {"rappel": round(vp / max(1, n_def), 3), "rappel typé": round(typ / max(1, n_def), 3),
              "type image juste": round(float(np.mean(y_pred[sel] == np.asarray(y_image)[sel])), 3),
              "défauts": n_def, "oubliés": fn, "fausses alertes": fp,
              "fausses alertes / image": round(fp / max(1, len(predictions_par_image)), 2),
              "coût": COUT_OUBLI_TOLE * fn + fp}
    if classe is None:
        sortie["précision boîtes"] = round(vp / max(1, vp + fp), 3)
    else:
        # Images d'un autre type nommées à tort comme la classe rare : fausses alarmes « défaut rare ».
        autres = ~sel
        sortie["images d'autres types nommées rares"] = int(np.sum(y_pred[autres] == classe))
    return sortie


def garder_au_seuil(brutes, seuil, seuils_par_classe: dict | None = None):
    """brutes : pour chaque image, liste de (boîte, score, type) obtenue avec un seuil très bas.
    Garde les boîtes dont le score atteint le seuil (ou le seuil propre à leur type, s'il est donné)."""
    seuils_par_classe = seuils_par_classe or {}
    return [[p for p in preds if p[1] >= seuils_par_classe.get(int(p[2]), seuil)] for preds in brutes]


def predire_yolo(modele, sources, taille: int = 320, seuil: float = 0.01):
    """Liste de (boîte, score, type) par image. NMS agnostique : deux boîtes de types différents sur le même
    défaut ne doivent pas compter comme une fausse alerte. sources : chemins ou images BGR (convention
    d'Ultralytics)."""
    sorties = []
    for r in modele.predict([str(s) if isinstance(s, Path) else s for s in sources], conf=seuil, imgsz=taille,
                            agnostic_nms=True, verbose=False, stream=True):
        b = r.boxes
        sorties.append(list(zip(b.xyxy.cpu().numpy().tolist(), b.conf.cpu().numpy().tolist(),
                                b.cls.cpu().numpy().astype(int).tolist())))
    return sorties


def choisir_seuil(brutes, verites, y_image, grille=None) -> tuple[float, list]:
    """Seuil de confiance de coût minimal (COUT_OUBLI_TOLE x oublis + fausses alertes) sur les images données
    (toujours la validation). Renvoie le seuil et la courbe complète."""
    grille = grille if grille is not None else np.round(np.arange(0.05, 0.96, 0.05), 2).tolist()
    courbe = [{"seuil": s, **bilan(garder_au_seuil(brutes, s), verites, y_image)} for s in grille]
    return min(courbe, key=lambda l: (l["coût"], -l["seuil"]))["seuil"], courbe


def entrainer_yolo(config: Path, nom: str, epoques: int = 20):
    """Charge les poids sauvegardés sauvegardes/<nom>.pt, ou fine-tune YOLOv8n (pré-entraîné sur COCO) et les
    sauvegarde. Réglages identiques pour tous les détecteurs du projet : 20 époques, images de 320 px, lots de 16,
    graine 0 ; Ultralytics garde l'époque de meilleur mAP sur la validation. Environ 15 à 20 min sur CPU."""
    import shutil

    poids = SAUVEGARDES / f"{nom}.pt"
    if not poids.exists():
        journal(f"Entraînement de {nom} ({epoques} époques sur CPU, environ 20 min)")
        dossier = tp.SORTIES / "yolo_projet" / nom
        modele = tp.charger_yolo("yolov8n.pt")
        with tp.Chrono() as c:
            modele.train(data=str(config), epochs=epoques, imgsz=320, batch=16, workers=0, plots=False, amp=False,
                         seed=0, deterministic=True, project=str(dossier.parent), name=nom, exist_ok=True,
                         verbose=False)
        shutil.copy(dossier / "weights" / "best.pt", poids)
        shutil.copy(dossier / "results.csv", SAUVEGARDES / f"{nom}_historique.csv")
        (SAUVEGARDES / f"{nom}_duree_s.txt").write_text(f"{c.secondes:.0f}")
    return tp.charger_yolo(str(poids))


def degrader(image_bgr, nom: str, graine: int = 0):
    """Une dégradation d'image (flou, exposition, bruit), pour tester la robustesse sans rien réentraîner."""
    import cv2

    x = image_bgr.astype(np.float32)
    if nom == "flou":
        x = cv2.GaussianBlur(x, (0, 0), 1.5)
    elif nom == "sous-exposition":
        x = x * 0.6
    elif nom == "surexposition":
        x = x * 1.4
    elif nom == "bruit":
        x = x + np.random.default_rng(graine).normal(0, 12, x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)
