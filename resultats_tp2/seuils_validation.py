"""TD 2, étape 7 : courbes précision / rappel / F1 du modèle fourni sur la VALIDATION, pour choisir les seuils.

Ce script ne lit que les images de validation : le seuil est fixé avant toute mesure sur le test. Il utilise
evaluer_detections et courbe_seuils du notebook et les mêmes prédictions que lui (conf = 0,01, 416 px).

Usage, depuis la racine du dépôt :
    uv run python resultats_tp2/seuils_validation.py
Résultat : resultats_tp2/seuils_validation.json
"""
import json
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "outils"))
sys.path.insert(0, str(RACINE))
import tp_utils as tp  # noqa: E402
from tp2_detection import courbe_seuils  # noqa: E402  (fonction @app.function du notebook)


def main():
    config = tp.preparer_construction_ppe()
    images = tp.lister_images(config.parent, "val")
    modele = tp.charger_yolo("tp2_yolov8n_ppe_20ep.pt")
    predictions = tp.predictions_yolo(modele, images, conf=0.01, taille=416)
    verites = [tp.lire_annotations(p) for p in images]
    seuils = [float(s) for s in np.round(np.arange(0.05, 0.96, 0.05), 2)]
    resultats = {}
    for nom in ["no_helmet", "helmet", "Person", "vest", "gloves"]:
        c = tp.PPE_CLASSES.index(nom)
        preds = [[(b, s) for b, s, k in zip(*p) if k == c] for p in predictions]
        ver = [list(vb[vc == c]) for vb, vc in verites]
        courbe = courbe_seuils(preds, ver, seuils)
        resultats[nom] = {"objets": sum(len(v) for v in ver), **{k: [round(float(x), 4) for x in v] for k, v in courbe.items()}}
    sortie = Path(__file__).resolve().parent / "seuils_validation.json"
    sortie.write_text(json.dumps(resultats, ensure_ascii=False, indent=1), encoding="utf-8")
    for nom, r in resultats.items():
        print(nom, r["objets"], "objets")
        for s, p, rp, f in zip(r["seuil"], r["precision"], r["rappel"], r["f1"]):
            print(f"  {s:.2f}  P {p:.3f}  R {rp:.3f}  F1 {f:.3f}")


if __name__ == "__main__":
    main()
