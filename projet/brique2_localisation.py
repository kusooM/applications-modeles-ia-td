import marimo

__generated_with = "0.25.1"
app = marimo.App(
    width="medium",
    app_title="Usine 4.0 - Brique 2 : localiser les défauts",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import json
    import shutil
    import sys
    import time
    from pathlib import Path

    import cv2
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    # Le dossier outils/ est à la racine du dépôt, un niveau au-dessus de projet/.
    sys.path.insert(0, str(Path(mo.notebook_dir()).parent / "outils"))
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    # Résultats sauvegardés avec le projet (projet/ est versionné, cache/ et sorties/ ne le sont pas)
    DOSSIER_RES = Path(mo.notebook_dir()) / "resultats_brique2"
    DOSSIER_RES.mkdir(exist_ok=True)
    return DOSSIER_RES, cv2, json, mo, np, pd, plt, shutil, time, tp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projet Usine 4.0 — Brique 2 : localiser les défauts sur la tôle

    **Groupe :** ... · **Membres :** ...

    Deuxième brique du projet, dans la suite de l'étape 11 du TD 2. Elle compare, **sur la validation
    uniquement**, une baseline classique réglée sérieusement et YOLOv8n fine-tuné. Le jeu de test (100 images par
    type) **n'est pas utilisé ici** : il est réservé à la mesure finale du système complet, à la fin du projet.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. La question et les données

    **Question métier :** sur la photo d'une zone de tôle, où sont les défauts, et de quel type sont-ils ?

    **Données :** NEU-DET, 1800 images 200 x 200 en niveaux de gris, 6 types, boîtes au format Pascal VOC.
    Découpage commun du projet, `tp.decoupage_neu()` : les mêmes images de test et de validation que la brique 1.
    L'étape 11 du TD utilise un autre découpage, aléatoire : son test recouvre l'entraînement et la validation
    d'ici. Ce notebook écrit donc ses données dans un dossier séparé et ne réutilise pas le modèle du TD.
    """)
    return


@app.cell
def _(mo, tp):
    dossier_neu = tp.DONNEES / "neu-yolo-commun"
    config_neu = (dossier_neu / "config.yaml" if (dossier_neu / "config.yaml").exists()
                  else tp.voc_vers_yolo(tp.DONNEES / "NEU", dossier_neu, tp.NEU_CLASSES, parties=tp.decoupage_neu()))
    images_va = tp.lister_images(dossier_neu, "val")
    verites_va = [tp.lire_annotations(_p) for _p in images_va]
    mo.md(f"Entraînement : **{len(tp.lister_images(dossier_neu, 'train'))}** images · validation : **{len(images_va)}** "
          f"({sum(len(_b) for _b, _ in verites_va)} boîtes) · test réservé (non lu ici) : "
          f"**{len(tp.lister_images(dossier_neu, 'test'))}** · types : {', '.join(tp.NEU_CLASSES)}")
    return config_neu, images_va, verites_va


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. La mesure commune

    Fonctions du TD 2, recopiées ici (elles ne s'importent pas d'un notebook à l'autre). Les deux méthodes sont
    comparées comme à l'étape 11 : une boîte est correcte si son IoU avec un défaut annoté atteint 0,3, quel que
    soit le type, car les contours des défauts sont flous et la baseline ne nomme pas le type.
    """)
    return


@app.function
def iou(boite_a, boite_b):
    """IoU entre deux boîtes [x1, y1, x2, y2]."""
    x1, y1 = max(boite_a[0], boite_b[0]), max(boite_a[1], boite_b[1])
    x2, y2 = min(boite_a[2], boite_b[2]), min(boite_a[3], boite_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = ((boite_a[2] - boite_a[0]) * (boite_a[3] - boite_a[1])
             + (boite_b[2] - boite_b[0]) * (boite_b[3] - boite_b[1]) - inter)
    return float(inter / union) if union > 0 else 0.0


@app.function
def compter(predictions, verites, seuil_iou=0.3):
    """Vrais positifs, fausses alertes et oublis sur une image, par score décroissant (règle du TODO 4 du TD 2)."""
    libres = list(range(len(verites)))
    vrais, fausses = 0, 0
    for boite, _ in sorted(predictions, key=lambda p: p[1], reverse=True):
        meilleur = max(((iou(boite, verites[j]), j) for j in libres), default=(0.0, None))
        if meilleur[1] is not None and meilleur[0] >= seuil_iou:
            vrais += 1
            libres.remove(meilleur[1])
        else:
            fausses += 1
    return vrais, fausses, len(libres)


@app.function
def cumuler(predictions_par_image, verites_par_image):
    """Additionne les comptes sur les images. Renvoie un dictionnaire tp, fp, fn, precision, rappel, f1."""
    vrais, fausses, oublis = 0, 0, 0
    for predictions, verites in zip(predictions_par_image, verites_par_image):
        a, b, c = compter(predictions, verites)
        vrais, fausses, oublis = vrais + a, fausses + b, oublis + c
    return {"tp": vrais, "fp": fausses, "fn": oublis, "precision": vrais / max(1, vrais + fausses),
            "rappel": vrais / max(1, vrais + oublis), "f1": 2 * vrais / max(1, 2 * vrais + fausses + oublis)}


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. La baseline classique

    Écart au fond local de la tôle (image très floutée), seuil à moyenne + k écarts-types, fermeture morphologique,
    composantes connexes. Par rapport à l'étape 11 du TD (36 réglages), la grille ajoute des flous, des seuils et
    des aires, et fait varier la taille de la fermeture : 320 réglages, comparés par le F1 sur la validation.
    """)
    return


@app.cell
def _(DOSSIER_RES, cv2, images_va, json, mo, np, tp, verites_va):
    def boites_depuis_masque(masque, aire_min):
        """Une boîte par composante connexe d'au moins aire_min pixels (TODO 3 du TD 2)."""
        _, _, stats, _ = cv2.connectedComponentsWithStats(masque.astype(np.uint8))
        return [[int(x), int(y), int(x + l), int(y + h)] for x, y, l, h, a in stats[1:] if a >= aire_min]

    def ecart_au_fond(chemin, sigma):
        """Écart absolu entre l'image et son fond local (flou gaussien d'écart-type sigma, en pixels)."""
        gris = cv2.cvtColor(tp.lire_image_rgb(chemin), cv2.COLOR_RGB2GRAY).astype(np.float32)
        return np.abs(gris - cv2.GaussianBlur(gris, (0, 0), sigma))

    def baseline(ecart, k, aire, noyau):
        """Seuil, fermeture et composantes : renvoie une liste de (boite, score), le score étant toujours 1."""
        masque = (ecart > ecart.mean() + k * ecart.std()).astype(np.uint8)
        masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, np.ones((noyau, noyau), np.uint8))
        return [(b, 1.0) for b in boites_depuis_masque(masque, aire)]

    _fichier = DOSSIER_RES / "baseline_grille_validation.json"
    if _fichier.exists():
        grille_baseline = json.loads(_fichier.read_text(encoding="utf-8"))
    else:
        grille_baseline = []
        _verites = [list(_b) for _b, _ in verites_va]
        for _sigma in (5, 10, 25, 50):
            _ecarts = [ecart_au_fond(_p, _sigma) for _p in images_va]
            for _k in (1.0, 1.5, 2.0, 2.5, 3.0):
                for _aire in (50, 150, 400, 1000):
                    for _noyau in (5, 9, 15, 25):
                        _r = cumuler([baseline(_e, _k, _aire, _noyau) for _e in _ecarts], _verites)
                        grille_baseline.append({"flou": _sigma, "k": _k, "aire": _aire, "fermeture": _noyau, **_r})
        grille_baseline.sort(key=lambda r: -r["f1"])
        _fichier.write_text(json.dumps(grille_baseline, ensure_ascii=False, indent=0), encoding="utf-8")
    reglage_baseline = grille_baseline[0]
    tp.tableau([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in grille_baseline[:5]], mo)
    return baseline, ecart_au_fond, reglage_baseline


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. YOLOv8n fine-tuné

    Mêmes réglages que l'étape 11 (320 px, batch 16, graine 0), mais 20 époques au lieu de 3, sur le découpage
    commun. Ultralytics garde les poids de la meilleure époque selon la validation. Les poids et l'historique sont
    sauvegardés dans `resultats_brique2/` : le notebook les recharge au lieu de réentraîner (supprimez-les pour
    tout refaire).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_yolo = mo.ui.run_button(label="Entraîner YOLOv8n (20 époques)")
    bouton_yolo
    return (bouton_yolo,)


@app.cell
def _(DOSSIER_RES, bouton_yolo, config_neu, mo, shutil, tp):
    _poids = DOSSIER_RES / "yolo_neu_20ep.pt"
    if not _poids.exists() and tp.lance(bouton_yolo):
        _dossier = tp.SORTIES / "yolo" / "brique2"
        _modele = tp.charger_yolo("yolov8n.pt")
        with tp.Chrono() as _c:
            _modele.train(data=str(config_neu), epochs=20, imgsz=320, batch=16, workers=0, plots=False, amp=False, seed=0,
                          project=str(_dossier.parent), name="brique2", exist_ok=True, verbose=False)
        shutil.copy(_dossier / "weights" / "best.pt", _poids)
        shutil.copy(_dossier / "results.csv", DOSSIER_RES / "yolo_historique.csv")
        (DOSSIER_RES / "yolo_duree_s.txt").write_text(f"{_c.secondes:.0f}")
    mo.stop(not _poids.exists(), mo.md("Cliquez pour lancer l'entraînement."))
    modele_neu = tp.charger_yolo(str(_poids))
    duree_yolo = float((DOSSIER_RES / "yolo_duree_s.txt").read_text())
    return duree_yolo, modele_neu


@app.cell
def _(DOSSIER_RES, config_neu, duree_yolo, mo, modele_neu, pd, plt, tp):
    _h = pd.read_csv(DOSSIER_RES / "yolo_historique.csv")
    _fig, _ax = plt.subplots(figsize=(6.5, 2.8))
    _ax.plot(_h["epoch"], _h["metrics/mAP50(B)"], label="mAP@0.5")
    _ax.plot(_h["epoch"], _h["metrics/mAP50-95(B)"], label="mAP@0.5:0.95")
    _ax.set_xlabel("époque")
    _ax.set_title("YOLOv8n sur la validation", fontsize=9)
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _r = modele_neu.val(data=str(config_neu), split="val", imgsz=320, batch=16, workers=0, plots=False, verbose=False)
    _lignes = [{"type": tp.NEU_CLASSES[int(_c)], "AP@0.5": round(float(_r.box.ap50[_k]), 3), "AP@0.5:0.95": round(float(_r.box.ap[_k]), 3)}
               for _k, _c in enumerate(_r.box.ap_class_index)]
    mo.vstack([_fig, mo.md(f"Entraînement : **{duree_yolo / 60:.0f} min** sur CPU. Validation : mAP@0.5 = **{_r.box.map50:.3f}**, "
                           f"mAP@0.5:0.95 = **{_r.box.map:.3f}**."), tp.tableau(_lignes, mo)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Choisir le seuil à partir des coûts

    **Hypothèse de coût, à confirmer par le groupe et par l'usine :** un défaut non vu coûte 10 fois plus qu'une
    fausse alerte (une tôle défectueuse livrée, contre quelques secondes de contrôle par un opérateur). Le seuil
    retenu minimise donc $10 \times \text{oublis} + \text{fausses alertes}$ sur la validation. La NMS est agnostique,
    comme à l'étape 11 : la mesure ignore le type, deux boîtes de types différents sur un même défaut compteraient
    sinon comme une fausse alerte.
    """)
    return


@app.cell
def _(images_va, modele_neu, np, plt, tp, verites_va):
    COUT_OUBLI = 10
    brutes_va = tp.predictions_yolo(modele_neu, images_va, conf=0.01, taille=320, agnostique=True)
    _verites = [list(_b) for _b, _ in verites_va]

    def garder(brutes, seuil):
        """Ne garde que les boîtes dont le score atteint le seuil."""
        return [[(b, s) for b, s in zip(bx, sc) if s >= seuil] for bx, sc, _ in brutes]

    courbe_yolo = [{"seuil": _s, **cumuler(garder(brutes_va, _s), _verites)} for _s in np.round(np.arange(0.05, 0.96, 0.05), 2).tolist()]
    for _l in courbe_yolo:
        _l["coût"] = COUT_OUBLI * _l["fn"] + _l["fp"]
    seuil_cout = min(courbe_yolo, key=lambda l: l["coût"])
    meilleur_f1 = max(courbe_yolo, key=lambda l: l["f1"])
    _fig, (_a, _b) = plt.subplots(1, 2, figsize=(9, 2.8))
    for _nom in ("precision", "rappel", "f1"):
        _a.plot([l["seuil"] for l in courbe_yolo], [l[_nom] for l in courbe_yolo], label=_nom)
    _a.legend(fontsize=8)
    _a.set_xlabel("seuil de confiance")
    _b.plot([l["seuil"] for l in courbe_yolo], [l["coût"] for l in courbe_yolo], color="tab:red")
    _b.axvline(seuil_cout["seuil"], color="k", lw=0.8, ls=":")
    _b.set_xlabel("seuil de confiance")
    _b.set_title(f"Coût : {COUT_OUBLI} x oublis + fausses alertes", fontsize=9)
    _fig.tight_layout()
    _fig
    return brutes_va, garder, meilleur_f1, seuil_cout


@app.cell
def _(
    baseline,
    ecart_au_fond,
    images_va,
    meilleur_f1,
    mo,
    modele_neu,
    reglage_baseline,
    seuil_cout,
    time,
    tp,
):
    # Temps par image : 30 images après un passage de chauffe, une par une, comme sur la ligne.
    _r = reglage_baseline
    modele_neu.predict(str(images_va[0]), imgsz=320, verbose=False)
    _t = time.perf_counter()
    for _p in images_va[:30]:
        modele_neu.predict(str(_p), conf=seuil_cout["seuil"], imgsz=320, agnostic_nms=True, verbose=False)
    _ms_yolo = (time.perf_counter() - _t) / 30 * 1000
    _t = time.perf_counter()
    for _p in images_va[:30]:
        baseline(ecart_au_fond(_p, _r["flou"]), _r["k"], _r["aire"], _r["fermeture"])
    _ms_baseline = (time.perf_counter() - _t) / 30 * 1000

    def _ligne(nom, r, ms):
        return {"méthode": nom, "précision": f"{r['precision']:.1%}", "rappel": f"{r['rappel']:.1%}", "F1": round(r["f1"], 3),
                "trouvés": r["tp"], "oubliés": r["fn"], "fausses alertes": r["fp"], "coût": 10 * r["fn"] + r["fp"], "ms/image": round(ms, 1)}

    tp.tableau([
        _ligne(f"baseline (flou {_r['flou']}, k {_r['k']}, aire {_r['aire']}, fermeture {_r['fermeture']})", _r, _ms_baseline),
        _ligne(f"YOLOv8n, seuil {meilleur_f1['seuil']} (meilleur F1)", meilleur_f1, _ms_yolo),
        _ligne(f"YOLOv8n, seuil {seuil_cout['seuil']} (coût minimal)", seuil_cout, _ms_yolo),
    ], mo)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Quels défauts sont les plus difficiles ?

    Rappel par type au seuil de coût minimal, et exemples d'oublis (en vert les défauts annotés, en rouge les boîtes
    retenues). La mesure reste celle de la section 2 : IoU d'au moins 0,3, sans tenir compte du type prédit.
    """)
    return


@app.cell
def _(brutes_va, garder, images_va, mo, seuil_cout, tp, verites_va):
    _preds = garder(brutes_va, seuil_cout["seuil"])
    _lignes = []
    for _c, _nom in enumerate(tp.NEU_CLASSES):
        _r = cumuler(_preds, [list(_vb[_vc == _c]) for _vb, _vc in verites_va])
        _lignes.append({"type": _nom, "défauts annotés": _r["tp"] + _r["fn"], "trouvés": _r["tp"], "oubliés": _r["fn"], "rappel": f"{_r['rappel']:.1%}"})
    # Les pires images : celles qui ont le plus d'oublis.
    _classement = sorted(range(len(images_va)), key=lambda i: -compter(_preds[i], list(verites_va[i][0]))[2])[:6]
    _imgs = []
    for _i in _classement:
        _vb = verites_va[_i][0]
        _im = tp.dessiner_boites(tp.Image.open(images_va[_i]).convert("RGB"), _vb, classes=[1] * len(_vb))
        _imgs.append(tp.dessiner_boites(_im, [b for b, _ in _preds[_i]], classes=[0] * len(_preds[_i]), epaisseur=2))
    mo.vstack([tp.tableau(_lignes, mo), tp.grille(_imgs, [images_va[_i].stem for _i in _classement], n_col=3, taille=2.8)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. SAM à partir des boîtes de YOLO

    Les masques de MobileSAM épousent-ils des défauts diffus ? Une image de validation par type, avec les boîtes de
    YOLO au seuil retenu comme indication. Il n'y a pas de masque annoté dans NEU-DET : la lecture est visuelle.
    """)
    return


@app.cell
def _(brutes_va, garder, images_va, np, seuil_cout, tp, verites_va):
    _sam = tp.charger_sam()
    _preds = garder(brutes_va, seuil_cout["seuil"])
    _imgs, _titres = [], []
    for _c, _nom in enumerate(tp.NEU_CLASSES):
        _i = next((i for i in range(len(images_va)) if (verites_va[i][1] == _c).any() and _preds[i]), None)
        if _i is None:
            continue
        _pil = tp.Image.open(images_va[_i]).convert("RGB")
        _boites = [[float(v) for v in b] for b, _ in _preds[_i]]
        _masques = _sam(_pil, bboxes=_boites, verbose=False)[0].masks.data.numpy()
        _part = [float(m.sum()) / max(1.0, (b[2] - b[0]) * (b[3] - b[1])) for m, b in zip(_masques, _boites)]
        # Masque en RGB : en niveaux de gris, un masque couvrant toute l'image serait normalisé et s'afficherait en noir.
        _union = np.repeat(_masques.any(0)[:, :, None], 3, axis=2).astype(np.uint8) * 255
        _imgs += [tp.dessiner_boites(_pil, _boites, classes=[0] * len(_boites), epaisseur=2), _union]
        _titres += [_nom, f"masque : {np.mean(_part):.0%} de la boîte"]
    tp.grille(_imgs, _titres, n_col=4, taille=2.4, cmap="gray")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Analyse des résultats

    Toutes ces mesures portent sur la validation : 120 images, 263 défauts annotés.

    **Baseline.** Sur 320 réglages, le meilleur F1 est de 0,451 (précision 49,5 %, rappel 41,4 %), et les cinq premiers
    restent entre 0,43 et 0,45 : la méthode plafonne, ce n'est pas un défaut de réglage. Elle cherche un écart local
    de luminosité, ce qui ne suffit pas à délimiter des textures diffuses.

    **YOLOv8n.** mAP@0.5 de 0,725 après 20 époques (18 min sur CPU). La courbe monte encore à la dernière époque : un
    entraînement plus long reste à essayer. À même mesure, YOLO au meilleur F1 (0,731) dépasse nettement la baseline,
    et il donne en plus le type du défaut.

    **Seuil.** Avec l'hypothèse d'un oubli 10 fois plus coûteux qu'une fausse alerte, le coût minimal est au seuil 0,10 :
    rappel 91,3 % (23 oublis) mais 269 fausses alertes, soit environ 2,2 par image, pour un coût de 499, contre 772 au
    meilleur F1 et 1651 pour la baseline. Ce choix dépend de l'hypothèse : avec un rapport de 3 au lieu de 10, le
    seuil 0,25 (coût 282) deviendrait préférable au seuil 0,10 (coût 338). Le rapport doit donc être fixé avec l'usine.

    **Types difficiles.** `crazing` (AP@0.5 de 0,418) et `rolled-in_scale` (0,576) sont les moins bien localisés ; le
    second a aussi le rappel le plus faible (79,5 %, 9 oublis sur 44). Ces deux défauts sont des textures diffuses
    sans contour net : sur `crazing_252` ou `crazing_267`, les boîtes annotées découpent une zone continue de façon
    assez arbitraire, et YOLO la découpe autrement. Une partie de ces erreurs dit donc l'ambiguïté de l'annotation
    plus qu'un défaut manqué. `patches` (0,945) est compact et contrasté, le cas le plus facile. Ces rappels reposent
    sur 25 à 65 défauts par type : les écarts de quelques points entre types ne sont pas significatifs.

    **SAM.** Une seule image par type, lecture visuelle : les masques suivent bien les objets nets (`patches`, et
    `scratches`, où le masque ne couvre que 23 % des boîtes et suit les rayures). Sur les défauts diffus, ils ne donnent
    rien de plus que la boîte : le masque remplit presque toute la boîte pour `crazing` et `rolled-in_scale`, et toute
    l'image pour `pitted_surface`, sans isoler les piqûres.

    **Limites.** Toutes les images de NEU-DET contiennent un défaut : le taux de fausses alertes sur une tôle saine n'est
    **pas** mesuré ici, alors que c'est le cas le plus fréquent sur une ligne. Une partie des 269 fausses alertes sont
    aussi des boîtes supplémentaires sur une zone réellement défectueuse. Le seuil et les réglages ont été choisis
    sur ces mêmes 120 images : ces chiffres sont donc un peu optimistes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Fiche de décision (brique 2, état provisoire : test non encore mesuré)

    | Rubrique | Réponse |
    |---|---|
    | Problème métier | Localiser et nommer les défauts sur une photo de tôle |
    | Baseline classique et son score (validation) | Écart au fond local, flou 25, k 2, aire 400, fermeture 15 : précision 49,5 %, rappel 41,4 %, F1 0,451 |
    | Modèle retenu et pourquoi | YOLOv8n, 20 époques, 320 px : rappel de 91,3 % contre 41,4 %, coût 3 fois plus faible, et il nomme le type |
    | Métrique principale et score (validation, IoU 0,3) | Coût 10 x oublis + fausses alertes : 499 contre 1651 pour la baseline ; mAP@0.5 de 0,725 |
    | Seuil retenu et justification | 0,10 : coût minimal avec un oubli à 10 fausses alertes (hypothèse à confirmer avec l'usine) |
    | Coût (entraînement, inférence, matériel) | 18 min d'entraînement sur CPU ; inférence très en dessous de la cadence d'une image par seconde (voir le tableau de la section 5) ; pas de GPU nécessaire en service |
    | Principaux cas d'échec | Textures diffuses (`crazing`, `rolled-in_scale`) : boîtes découpées autrement que l'annotation, 2,2 fausses alertes par image au seuil retenu |
    | Le deep learning est-il justifié ici ? | Oui sur la validation : F1 de 0,731 contre 0,451 à leur meilleur réglage. À confirmer sur le test |
    | Déployable en l'état ? Sinon, que manque-t-il ? | Non : il manque la mesure sur le test, une mesure sur des tôles saines, la validation du rapport de coût par l'usine, et l'optimisation prévue au Jour 6 |
    """)
    return


if __name__ == "__main__":
    app.run()
