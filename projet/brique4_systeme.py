import marimo

__generated_with = "0.25.1"
app = marimo.App(
    width="medium",
    app_title="Usine 4.0 - Brique 4 : système complet",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import json
    import platform
    import shutil
    import sys
    import time
    from pathlib import Path

    import cv2
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from PIL import Image
    from skimage.feature import hog, local_binary_pattern
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    # Le dossier outils/ est à la racine du dépôt, un niveau au-dessus de projet/.
    sys.path.insert(0, str(Path(mo.notebook_dir()).parent / "outils"))
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    DOSSIER_PROJET = Path(mo.notebook_dir())
    DOSSIER_RES = DOSSIER_PROJET / "resultats_brique4"
    DOSSIER_RES.mkdir(exist_ok=True)
    return (
        DOSSIER_PROJET,
        DOSSIER_RES,
        Image,
        SVC,
        StandardScaler,
        cv2,
        hog,
        json,
        local_binary_pattern,
        make_pipeline,
        mo,
        np,
        platform,
        plt,
        shutil,
        time,
        torch,
        tp,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projet Usine 4.0 — Brique 4 : le système d'inspection complet

    **Groupe :** ... · **Membres :** ...

    Cette brique assemble le système à partir des briques 1 et 2, fixe tous les choix restants **sur la
    validation** (règle de décision du type, optimisation, mesure de cadence, robustesse), puis mesure **une
    seule fois** le système retenu et la référence sans deep learning sur le **test** (section 7). Elle se termine
    par le plan de suivi en service.

    Toutes les images viennent du découpage commun `tp.decoupage_neu()` : 100 images de test et 20 de
    validation par type, le reste en entraînement. Aucune image de test n'a servi à entraîner ou régler un modèle
    du système, dans aucune brique.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Le système et la référence

    **Système retenu : un seul modèle, YOLOv8n (brique 2).** Il localise les défauts et donne leur type. Le
    classifieur EfficientNet-B0 de la brique 1 n'ajoute rien : sur la validation, le type de l'image déduit de
    YOLO (type de la boîte la plus sûre) est juste aussi souvent que celui d'EfficientNet (section 2). Un seul
    réseau, c'est un seul modèle à maintenir et un temps de traitement plus court.

    **Référence sans deep learning, réglée sur la validation :**

    - type de l'image : HOG + LBP multi-échelle + histogramme d'intensité, SVM RBF (le meilleur descripteur de la
      brique 1). Pour une comparaison équitable avec YOLO, il est **réentraîné ici sur toutes les images
      d'entraînement** (les mêmes que YOLO, et non 30 par type comme dans la brique 1), et son C est re-choisi
      sur la validation ;
    - localisation : écart au fond local, avec le meilleur des 320 réglages de la brique 2. Chaque boîte reçoit
      le type prédit par le SVM pour l'image.

    **Hypothèse de coût (la même que la brique 2, à faire valider par l'usine)** : un défaut non vu coûte autant
    que **10 fausses alertes**. Le seuil de confiance de YOLO, 0,10, en découle (brique 2, section 5).
    """)
    return


@app.cell
def _(DOSSIER_PROJET, json, mo, np, tp):
    dossier_neu = tp.DONNEES / "neu-yolo-commun"
    config_neu = (dossier_neu / "config.yaml" if (dossier_neu / "config.yaml").exists()
                  else tp.voc_vers_yolo(tp.DONNEES / "NEU", dossier_neu, tp.NEU_CLASSES, parties=tp.decoupage_neu()))
    images = {p: tp.lister_images(dossier_neu, p) for p in ("train", "val", "test")}
    verites = {p: [tp.lire_annotations(_i) for _i in images[p]] for p in ("val", "test")}

    def type_image(classes):
        """Type d'une image : le type le plus fréquent parmi ses défauts annotés."""
        return int(np.bincount(classes, minlength=6).argmax())

    y_image = {p: np.array([type_image(c) for _, c in verites[p]]) for p in ("val", "test")}
    SEUIL_CONF, COUT_OUBLI = 0.10, 10
    reglage_loc_baseline = json.loads((DOSSIER_PROJET / "resultats_brique2" / "baseline_grille_validation.json")
                                      .read_text(encoding="utf-8"))[0]
    mo.md(f"Images : {len(images['train'])} entraînement · {len(images['val'])} validation "
          f"({sum(len(b) for b, _ in verites['val'])} défauts) · {len(images['test'])} test "
          f"({sum(len(b) for b, _ in verites['test'])} défauts). Seuil YOLO : {SEUIL_CONF}. "
          f"Réglage de la localisation de référence (brique 2) : flou {reglage_loc_baseline['flou']}, "
          f"k {reglage_loc_baseline['k']}, aire {reglage_loc_baseline['aire']}, fermeture {reglage_loc_baseline['fermeture']}.")
    return (
        COUT_OUBLI,
        SEUIL_CONF,
        config_neu,
        images,
        reglage_loc_baseline,
        verites,
        y_image,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Fonctions communes

    La mesure de localisation est celle de la brique 2 (recopiée) : une boîte est correcte si son IoU avec un
    défaut annoté atteint 0,3, quel que soit le type. On ajoute un **rappel typé** : défaut trouvé **et** avec
    le bon type.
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
def compter(predictions, verites, classes_verites=None, seuil_iou=0.3):
    """Vrais positifs, fausses alertes, oublis (et vrais positifs du bon type) sur une image.
    predictions : liste de (boîte, score, type) ; appariement glouton par score décroissant (brique 2)."""
    libres = list(range(len(verites)))
    vrais, fausses, bons_types = 0, 0, 0
    for boite, _, classe in sorted(predictions, key=lambda p: p[1], reverse=True):
        meilleur = max(((iou(boite, verites[j]), j) for j in libres), default=(0.0, None))
        if meilleur[1] is not None and meilleur[0] >= seuil_iou:
            vrais += 1
            if classes_verites is not None and int(classes_verites[meilleur[1]]) == int(classe):
                bons_types += 1
            libres.remove(meilleur[1])
        else:
            fausses += 1
    return vrais, fausses, len(libres), bons_types


@app.cell
def _(COUT_OUBLI, np):
    def bilan_systeme(predictions_par_image, verites_par_image, y_vrai):
        """Toutes les métriques du système sur un ensemble d'images.
        predictions_par_image : pour chaque image, liste de (boîte, score, type)."""
        vp = fp = fn = typ = 0
        for preds, (vb, vc) in zip(predictions_par_image, verites_par_image):
            a, b, c, d = compter(preds, list(vb), vc)
            vp, fp, fn, typ = vp + a, fp + b, fn + c, typ + d
        # Type de l'image : celui de la boîte la plus sûre (aucune boîte = aucun type, compté faux).
        y_pred = np.array([max(p, key=lambda q: q[1])[2] if p else -1 for p in predictions_par_image])
        n_def = vp + fn
        return {"type image (accuracy)": round(float(np.mean(y_pred == y_vrai)), 4),
                "précision boîtes": round(vp / max(1, vp + fp), 3), "rappel": round(vp / max(1, n_def), 3),
                "rappel typé": round(typ / max(1, n_def), 3), "F1": round(2 * vp / max(1, 2 * vp + fp + fn), 3),
                "trouvés": vp, "oubliés": fn, "fausses alertes": fp,
                "fausses alertes / image": round(fp / len(predictions_par_image), 2),
                "coût": COUT_OUBLI * fn + fp, "_y_pred": y_pred}
    return (bilan_systeme,)


@app.cell
def _(DOSSIER_PROJET, SEUIL_CONF, tp):
    modele_yolo = tp.charger_yolo(str(DOSSIER_PROJET / "resultats_brique2" / "yolo_neu_20ep.pt"))

    def predire_yolo(modele, sources, taille=320, seuil=SEUIL_CONF):
        """Liste (boîte, score, type) par image. sources : chemins, ou tableaux BGR (convention d'Ultralytics).
        NMS agnostique, comme dans la brique 2."""
        sorties = []
        for r in modele.predict([s if not hasattr(s, "suffix") else str(s) for s in sources], conf=seuil, imgsz=taille,
                                agnostic_nms=True, verbose=False, stream=True):
            b = r.boxes
            sorties.append(list(zip(b.xyxy.cpu().numpy().tolist(), b.conf.cpu().numpy().tolist(),
                                    b.cls.cpu().numpy().astype(int).tolist())))
        return sorties
    return modele_yolo, predire_yolo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Les choix faits sur la validation

    ### 2.1 Faut-il un classifieur en plus de YOLO ?
    """)
    return


@app.cell
def _(
    DOSSIER_PROJET,
    bilan_systeme,
    images,
    mo,
    modele_yolo,
    np,
    predire_yolo,
    torch,
    tp,
    verites,
    y_image,
):
    import torch.nn as _nn

    preds_val_ref = predire_yolo(modele_yolo, images["val"])
    bilan_val_ref = bilan_systeme(preds_val_ref, verites["val"], y_image["val"])
    # Classifieur de la brique 1 (EfficientNet-B0 fine-tuné), sur les mêmes images de validation.
    _effnet = tp.charger_modele("efficientnet_b0")
    _effnet.classifier = _nn.Sequential(_nn.Dropout(0.2), _nn.Linear(1280, 6))
    _effnet.load_state_dict(torch.load(DOSSIER_PROJET / "resultats_brique1" / "finetune_meilleur.pt", map_location="cpu")["etat"])
    _pred_eff, _ = tp.predire(_effnet.eval(), tp.DatasetImages([str(p) for p in images["val"]], list(y_image["val"]),
                                                                tp.transformation(224)))
    tp.tableau([
        {"règle de type": "YOLO : type de la boîte la plus sûre", "accuracy validation": bilan_val_ref["type image (accuracy)"],
         "erreurs": int(np.sum(bilan_val_ref["_y_pred"] != y_image["val"]))},
        {"règle de type": "EfficientNet-B0 fine-tuné (brique 1)", "accuracy validation": round(float(np.mean(_pred_eff == y_image["val"])), 4),
         "erreurs": int(np.sum(_pred_eff != y_image["val"]))},
    ], mo)
    return bilan_val_ref, preds_val_ref


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.2 La référence réentraînée sur toutes les images d'entraînement
    """)
    return


@app.cell
def _(
    DOSSIER_RES,
    SVC,
    StandardScaler,
    hog,
    json,
    local_binary_pattern,
    make_pipeline,
    mo,
    np,
    tp,
):
    def descripteurs_hog_texture(chemin):
        """HOG (image 128 x 128) + LBP uniforme à 3 échelles + histogramme d'intensité (brique 1, recopié)."""
        gris = np.asarray(tp.Image.open(chemin).convert("L"))
        petit = np.asarray(tp.Image.open(chemin).convert("L").resize((128, 128))) / 255.0
        parties = [hog(petit, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))]
        for P, R in ((8, 1), (16, 2), (24, 3)):
            h, _ = np.histogram(local_binary_pattern(gris, P, R, method="uniform"), bins=P + 2, range=(0, P + 2))
            parties.append(h / h.sum())
        h, _ = np.histogram(gris, bins=16, range=(0, 256))
        parties.append(h / h.sum())
        return np.concatenate(parties)

    # Mêmes images que YOLO : toute la partie « train » du découpage commun (charger_neu, sans limite par type).
    _tr, _ytr, _va, _yva, _, _, _ = tp.charger_neu(n_train_par_classe=10_000, n_val_par_classe=20, n_test_par_classe=100)
    _f_tr = np.stack([descripteurs_hog_texture(p) for p in _tr])
    _f_va = np.stack([descripteurs_hog_texture(p) for p in _va])
    _grille = []
    for _C in (0.1, 1, 10, 100):
        _svm = make_pipeline(StandardScaler(), SVC(C=_C)).fit(_f_tr, _ytr)
        _grille.append((float(np.mean(_svm.predict(_f_va) == np.asarray(_yva))), _C, _svm))
    _acc, C_svm, svm_reference = max(_grille, key=lambda g: g[0])
    (DOSSIER_RES / "svm_reference.json").write_text(json.dumps({"C": C_svm, "accuracy validation": _acc,
                                                                 "images entraînement": len(_tr)}), encoding="utf-8")
    mo.md(f"SVM de référence : {len(_tr)} images d'entraînement, C retenu sur la validation = **{C_svm}** "
          f"(accuracy de validation par image {_acc:.1%} ; grille : "
          + ", ".join(f"C={c} : {a:.1%}" for a, c, _ in _grille) + ").")
    return descripteurs_hog_texture, svm_reference


@app.cell
def _(cv2, descripteurs_hog_texture, np, reglage_loc_baseline, svm_reference, tp):
    def systeme_reference(chemin):
        """Référence complète pour une image : boîtes par écart au fond local, type donné par le SVM."""
        r = reglage_loc_baseline
        gris = cv2.cvtColor(tp.lire_image_rgb(chemin), cv2.COLOR_RGB2GRAY).astype(np.float32)
        ecart = np.abs(gris - cv2.GaussianBlur(gris, (0, 0), r["flou"]))
        masque = (ecart > ecart.mean() + r["k"] * ecart.std()).astype(np.uint8)
        masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, np.ones((r["fermeture"], r["fermeture"]), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(masque)
        boites = [[int(x), int(y), int(x + l), int(y + h)] for x, y, l, h, a in stats[1:] if a >= r["aire"]]
        classe = int(svm_reference.predict(descripteurs_hog_texture(chemin)[None])[0])
        return [(b, 1.0, classe) for b in boites]
    return (systeme_reference,)


@app.cell
def _(bilan_systeme, bilan_val_ref, images, mo, systeme_reference, tp, verites, y_image):
    preds_val_baseline = [systeme_reference(p) for p in images["val"]]
    bilan_val_baseline = bilan_systeme(preds_val_baseline, verites["val"], y_image["val"])
    _sans = lambda b: {k: v for k, v in b.items() if not k.startswith("_")}
    tp.tableau([{"système (validation)": "référence : écart au fond + SVM", **_sans(bilan_val_baseline)},
                {"système (validation)": "YOLOv8n, 320 px, seuil 0,10", **_sans(bilan_val_ref)}], mo)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Tient-il la cadence ? Mesure du temps sur CPU

    **Protocole.** Image par image, comme sur la ligne : lecture du fichier, prétraitement, réseau,
    post-traitement (NMS). 5 passages de chauffe non comptés, puis 60 images de validation. On donne la moyenne
    et le 95e centile. Deux configurations : tous les cœurs disponibles, et **un seul cœur**, pour représenter un
    PC de ligne plus modeste que la machine de mesure. Le budget est de **1 000 ms** par image.
    """)
    return


@app.cell
def _(images, np, platform, time, torch):
    def chronometrer(traiter, chemins, n=60, chauffe=5):
        """Temps par image (ms) : moyenne et 95e centile, après quelques passages de chauffe."""
        for p in chemins[:chauffe]:
            traiter(p)
        durees = []
        for p in chemins[:n]:
            t = time.perf_counter()
            traiter(p)
            durees.append((time.perf_counter() - t) * 1000)
        return {"moyenne (ms)": round(float(np.mean(durees)), 1), "95e centile (ms)": round(float(np.percentile(durees, 95)), 1)}

    THREADS_MAX = torch.get_num_threads()
    machine = f"{platform.processor() or platform.machine()}, {THREADS_MAX} threads PyTorch, {platform.system()} {platform.release()}"
    chemins_chrono = images["val"]
    return THREADS_MAX, chemins_chrono, chronometrer, machine


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Optimisations (mesurées sur la validation)

    La cadence est largement tenue (section 5), mais un modèle plus léger permettrait un PC moins cher ou
    plusieurs caméras par PC. Trois pistes, chacune jugée sur son **gain de temps** et sa **perte de qualité**,
    mesurés sur les mêmes images de validation :

    1. **Export TorchScript** : le modèle est figé en un graphe exécutable sans le code Python d'Ultralytics
       (même principe que l'export ONNX ; ONNX lui-même demanderait une bibliothèque absente de l'environnement
       du projet, que l'on s'interdit d'ajouter sans accord).
    2. **Réduction de la résolution d'entrée** : 256 et 224 px au lieu de 320 (le calcul d'un réseau
       convolutif croît comme le carré de la résolution), sans réentraîner.
    3. **Quantification int8** : essayée avec les outils de PyTorch 2.14 (quantification statique FX, moteur
       `onednn`, le seul disponible). Elle **échoue** sur YOLOv8 : les blocs C2f découpent les tenseurs avec
       `chunk`, que le traceur FX ne sait pas suivre, et l'API FX est dépréciée au profit d'une bibliothèque
       (`torchao`) absente de l'environnement. On le note comme une limite et l'on n'insiste pas.

    **Règle de décision, fixée avant la mesure** : une optimisation est retenue si, sur la validation, le coût
    $10 \times \text{oublis} + \text{fausses alertes}$ n'augmente pas de plus de 5 % **et** l'accuracy du type
    ne baisse pas de plus d'un point ; parmi celles retenues, on prend la plus rapide (sur un cœur).
    """)
    return


@app.cell
def _(
    DOSSIER_RES,
    THREADS_MAX,
    bilan_systeme,
    bilan_val_ref,
    chemins_chrono,
    chronometrer,
    images,
    json,
    mo,
    modele_yolo,
    predire_yolo,
    shutil,
    systeme_reference,
    torch,
    tp,
    verites,
    y_image,
):
    from ultralytics import YOLO as _YOLO

    # Export TorchScript, une fois, rangé dans resultats_brique4/ (fichier versionné avec le projet).
    _ts = DOSSIER_RES / "yolo_neu_20ep_320.torchscript"
    if not _ts.exists():
        _sortie = modele_yolo.export(format="torchscript", imgsz=320, verbose=False)
        shutil.move(str(_sortie), _ts)
    modele_ts = _YOLO(str(_ts), task="detect")

    VARIANTES = {
        "YOLOv8n PyTorch, 320 px (référence)": (modele_yolo, 320),
        "YOLOv8n TorchScript, 320 px": (modele_ts, 320),
        "YOLOv8n PyTorch, 256 px": (modele_yolo, 256),
        "YOLOv8n PyTorch, 224 px": (modele_yolo, 224),
    }
    # Les mesures sont sauvegardées : le notebook les relit (les temps varient de quelques % d'une exécution à
    # l'autre, le texte d'analyse s'appuie sur cette mesure). Supprimez le fichier pour tout remesurer.
    _fichier = DOSSIER_RES / "optimisations_validation.json"
    optimisations = json.loads(_fichier.read_text(encoding="utf-8")) if _fichier.exists() else []
    for _nom, (_m, _taille) in ([] if optimisations else VARIANTES.items()):
        _b = bilan_val_ref if "référence" in _nom else bilan_systeme(predire_yolo(_m, images["val"], _taille), verites["val"], y_image["val"])
        _ligne = {"variante": _nom, "type image (accuracy)": _b["type image (accuracy)"], "rappel": _b["rappel"],
                  "fausses alertes / image": _b["fausses alertes / image"], "coût": _b["coût"]}
        for _threads in (THREADS_MAX, 1):
            torch.set_num_threads(_threads)
            _t = chronometrer(lambda p, m=_m, s=_taille: predire_yolo(m, [p], s), chemins_chrono)
            _ligne[f"ms/image, {_threads} thread(s)"] = _t["moyenne (ms)"]
            _ligne[f"p95, {_threads} thread(s)"] = _t["95e centile (ms)"]
        optimisations.append(_ligne)
    if not _fichier.exists():
        # La référence sans deep learning, chronométrée de la même façon.
        _ligne = {"variante": "référence sans deep learning (écart au fond + SVM)"}
        for _threads in (THREADS_MAX, 1):
            torch.set_num_threads(_threads)
            _t = chronometrer(systeme_reference, chemins_chrono)
            _ligne[f"ms/image, {_threads} thread(s)"] = _t["moyenne (ms)"]
            _ligne[f"p95, {_threads} thread(s)"] = _t["95e centile (ms)"]
        optimisations.append(_ligne)
        torch.set_num_threads(THREADS_MAX)
        _fichier.write_text(json.dumps(optimisations, ensure_ascii=False, indent=1), encoding="utf-8")

    # Règle de décision fixée à l'avance.
    _ref = optimisations[0]
    _admissibles = [o for o in optimisations[:4]
                    if o["coût"] <= 1.05 * _ref["coût"] and o["type image (accuracy)"] >= _ref["type image (accuracy)"] - 0.01]
    variante_retenue = min(_admissibles, key=lambda o: o["ms/image, 1 thread(s)"])["variante"]
    mo.vstack([tp.tableau(optimisations, mo), mo.md(f"Variante retenue par la règle de décision : **{variante_retenue}**.")])
    return VARIANTES, optimisations, variante_retenue


@app.cell
def _(machine, mo):
    mo.md(f"Machine de mesure : **{machine}** (processeur Intel Core i5-12400F, 6 cœurs, 16 Go de mémoire, sans GPU utilisé).")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Robustesse à des conditions dégradées (validation)

    Une caméra se salit, l'éclairage change, le capteur vieillit. On dégrade les images de validation et on
    mesure le système retenu, sans rien réentraîner : **flou** (gaussien, écart-type 1,5 px), **sous-exposition**
    (intensités × 0,6), **surexposition** (× 1,4, saturées à 255), **bruit** (gaussien, écart-type 12 niveaux de gris).
    Ces mêmes dégradations servent ensuite à fixer les seuils du plan de suivi (section 9).
    """)
    return


@app.cell
def _(cv2, np):
    def degrader(image_bgr, nom, graine=0):
        """Une des quatre dégradations, appliquée à une image BGR uint8."""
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

    DEGRADATIONS = ["aucune", "flou", "sous-exposition", "surexposition", "bruit"]
    return DEGRADATIONS, degrader


@app.cell
def _(
    DEGRADATIONS,
    DOSSIER_RES,
    VARIANTES,
    bilan_systeme,
    cv2,
    degrader,
    images,
    json,
    mo,
    np,
    predire_yolo,
    tp,
    variante_retenue,
    verites,
    y_image,
):
    _m, _taille = VARIANTES[variante_retenue]
    robustesse, indicateurs_degrades = [], {}
    for _i, _d in enumerate(DEGRADATIONS):
        _imgs = [degrader(cv2.imread(str(p)), _d, graine=_k) for _k, p in enumerate(images["val"])]
        _preds = predire_yolo(_m, _imgs, _taille)
        _b = bilan_systeme(_preds, verites["val"], y_image["val"])
        # Indicateurs observables en service (sans vérité terrain), image par image, réutilisés par le plan de suivi.
        _ind = {"luminosité moyenne": np.array([im.mean() for im in _imgs]),
                "contraste (écart-type des pixels)": np.array([im.std() for im in _imgs]),
                "confiance de la boîte la plus sûre": np.array([max([q[1] for q in p], default=0.0) for p in _preds]),
                "boîtes / image": np.array([len(p) for p in _preds], float)}
        indicateurs_degrades[_d] = _ind
        robustesse.append({"dégradation": _d, **{k: _b[k] for k in ("type image (accuracy)", "rappel", "rappel typé",
                                                                    "fausses alertes / image", "coût")},
                           **{k: round(float(v.mean()), 3) for k, v in _ind.items()}})
    (DOSSIER_RES / "robustesse_validation.json").write_text(json.dumps(robustesse, ensure_ascii=False, indent=1), encoding="utf-8")
    tp.tableau(robustesse, mo)
    return indicateurs_degrades, robustesse


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Récapitulatif des choix (tous faits sur la validation)

    | Choix | Valeur retenue | D'où vient-elle ? |
    |---|---|---|
    | Découpage du problème | un détecteur seul (YOLOv8n), qui localise et nomme | section 2.1 : un classifieur en plus ne gagne rien |
    | Modèle | YOLOv8n fine-tuné 20 époques, 320 px | brique 2 |
    | Seuil de confiance | 0,10 | brique 2 : coût $10 \times$ oublis $+$ fausses alertes minimal |
    | Type de l'image | type de la boîte la plus sûre | section 2.1 |
    | Optimisation | variante choisie par la règle de la section 4 | section 4 |
    | Référence | écart au fond (brique 2) + SVM HOG/LBP réentraîné (C choisi en 2.2) | sections 1 et 2.2 |

    ## 7. Mesure finale sur le test (une seule fois)

    Les 600 images de test (100 par type) n'ont été lues par aucun notebook avant cette cellule. On y mesure le
    système retenu, la référence, et le modèle non optimisé (pour mesurer aussi sur le test ce que l'optimisation
    fait perdre).
    """)
    return


@app.cell
def _(
    DOSSIER_RES,
    VARIANTES,
    bilan_systeme,
    config_neu,
    images,
    json,
    mo,
    modele_yolo,
    predire_yolo,
    systeme_reference,
    tp,
    variante_retenue,
    verites,
    y_image,
):
    _m, _taille = VARIANTES[variante_retenue]
    preds_test = {"référence sans deep learning": [systeme_reference(p) for p in images["test"]],
                  "YOLOv8n PyTorch, 320 px (non optimisé)": predire_yolo(modele_yolo, images["test"], 320)}
    preds_test[f"SYSTÈME RETENU : {variante_retenue}"] = predire_yolo(_m, images["test"], _taille)
    bilans_test = {n: bilan_systeme(p, verites["test"], y_image["test"]) for n, p in preds_test.items()}
    _map = modele_yolo.val(data=str(config_neu), split="test", imgsz=_taille, batch=16, workers=0, plots=False, verbose=False)
    ap_par_type_test = {tp.NEU_CLASSES[int(_c)]: round(float(_map.box.ap50[_k]), 3) for _k, _c in enumerate(_map.box.ap_class_index)}
    _lignes = [{"système (test)": n, **{k: v for k, v in b.items() if not k.startswith("_")}} for n, b in bilans_test.items()]
    (DOSSIER_RES / "resultats_test.json").write_text(json.dumps({"systèmes": _lignes, "mAP@0.5 test": round(float(_map.box.map50), 3),
                                                                "AP@0.5 par type": ap_par_type_test}, ensure_ascii=False, indent=1),
                                                    encoding="utf-8")
    mo.vstack([tp.tableau(_lignes, mo),
               mo.md(f"YOLOv8n à {_taille} px sur le test : mAP@0.5 = **{_map.box.map50:.3f}** (IoU 0,5, types compris). "
                     "AP@0.5 par type : " + ", ".join(f"{k} {v}" for k, v in ap_par_type_test.items()) + ".")])
    return bilans_test, preds_test


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Où le système se trompe-t-il ? (test)
    """)
    return


@app.cell
def _(COUT_OUBLI, DOSSIER_RES, bilans_test, json, mo, np, preds_test, tp, verites, y_image):
    _cle = next(n for n in preds_test if n.startswith("SYSTÈME"))
    _preds = preds_test[_cle]
    par_type_test = []
    for _c, _nom in enumerate(tp.NEU_CLASSES):
        _sel = np.flatnonzero(y_image["test"] == _c)
        _vp = _fp = _fn = _typ = 0
        for _i in _sel:
            _a, _b, _cc, _d = compter(_preds[_i], list(verites["test"][_i][0]), verites["test"][_i][1])
            _vp, _fp, _fn, _typ = _vp + _a, _fp + _b, _fn + _cc, _typ + _d
        par_type_test.append({"type": _nom, "images": len(_sel),
                              "type image juste": f"{np.mean(bilans_test[_cle]['_y_pred'][_sel] == _c):.0%}",
                              "défauts": _vp + _fn, "rappel": f"{_vp / max(1, _vp + _fn):.1%}", "oubliés": _fn,
                              "fausses alertes / image": round(_fp / len(_sel), 2), "coût": COUT_OUBLI * _fn + _fp})
    (DOSSIER_RES / "test_par_type.json").write_text(json.dumps(par_type_test, ensure_ascii=False, indent=1), encoding="utf-8")
    _mat, _fig = tp.matrice_confusion(y_image["test"], np.where(bilans_test[_cle]["_y_pred"] < 0, 0, bilans_test[_cle]["_y_pred"]),
                                      tp.NEU_CLASSES, taille=4.2)
    mo.vstack([tp.tableau(par_type_test, mo),
               mo.hstack([_fig, mo.md("Matrice de confusion du type de l'image (test). Une image sans aucune boîte "
                                      "est comptée ici comme `crazing` ; elle est comptée fausse dans l'accuracy.")], justify="start")])
    return (par_type_test,)


@app.cell
def _(Image, images, mo, preds_test, tp, verites):
    _cle = next(n for n in preds_test if n.startswith("SYSTÈME"))
    _preds = preds_test[_cle]
    # Les 6 images de test qui ont le plus d'oublis (vert : défauts annotés ; autres couleurs : boîtes du système).
    _pires = sorted(range(len(images["test"])), key=lambda i: -compter(_preds[i], list(verites["test"][i][0]))[2])[:6]
    _imgs = []
    for _i in _pires:
        _vb = verites["test"][_i][0]
        _im = tp.dessiner_boites(Image.open(images["test"][_i]).convert("RGB"), _vb, classes=[1] * len(_vb))
        _imgs.append(tp.dessiner_boites(_im, [p[0] for p in _preds[_i]], classes=[0] * len(_preds[_i]), epaisseur=2))
    mo.vstack([mo.md("**Images de test avec le plus d'oublis** (vert : annotation ; rouge : système)"),
               tp.grille(_imgs, [images["test"][_i].stem for _i in _pires], n_col=3, taille=2.8)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Plan de suivi en service

    Sur la ligne, la vérité terrain n'arrive qu'avec retard (contrôle humain d'un échantillon). On surveille donc
    deux familles de grandeurs : celles **observables à chaque image** (sans vérité), qui donnent l'alerte vite,
    et celles qui demandent un **contrôle humain**, qui confirment.

    **Seuils des grandeurs observables.** On les suit en moyenne glissante sur 100 images (moins de deux minutes de
    ligne). La plage normale est la moyenne de référence (validation) plus ou moins **3 erreurs standard** d'une
    moyenne de 100 images ($3\,\sigma / \sqrt{100}$, $\sigma$ étant l'écart-type image par image) : sortir de cette
    plage par hasard est très improbable. La dernière colonne indique, parmi les dégradations de la section 5,
    celles qui font sortir la moyenne de sa plage : c'est la preuve que l'indicateur voit le problème.
    Ces références devront être **recalculées sur les deux premières semaines de production**, car la ligne
    verra surtout des tôles saines, absentes de NEU-DET.
    """)
    return


@app.cell
def _(DOSSIER_RES, indicateurs_degrades, json, mo, np, optimisations, tp, variante_retenue):
    _ref = indicateurs_degrades["aucune"]
    _lat = next(o for o in optimisations if o["variante"] == variante_retenue)
    N_LOT = 100  # taille de la moyenne glissante, en images

    plan_suivi = []
    for _cle, _quoi in [("luminosité moyenne", "dérive de l'éclairage ou de l'exposition"),
                        ("contraste (écart-type des pixels)", "caméra sale, mise au point, bruit du capteur"),
                        ("confiance de la boîte la plus sûre", "images différentes de l'entraînement (nouveau défaut, nouvelle tôle)"),
                        ("boîtes / image", "hausse des alertes (dérive) ou silence du modèle")]:
        _m, _s = float(_ref[_cle].mean()), float(_ref[_cle].std())
        _bas, _haut = _m - 3 * _s / np.sqrt(N_LOT), _m + 3 * _s / np.sqrt(N_LOT)
        _vus = [d for d in indicateurs_degrades if d != "aucune"
                and not (_bas <= float(indicateurs_degrades[d][_cle].mean()) <= _haut)]
        plan_suivi.append({"grandeur (moyenne sur 100 images)": _cle, "ce qu'elle signale": _quoi,
                           "référence (validation)": round(_m, 3), "alerte si <": round(_bas, 3), "alerte si >": round(_haut, 3),
                           "dégradations détectées": ", ".join(_vus) or "aucune"})
    plan_suivi.append({"grandeur (moyenne sur 100 images)": "temps de traitement, 95e centile", "ce qu'elle signale": "PC surchargé, cadence menacée",
                       "référence (validation)": f"{_lat['p95, 1 thread(s)']} ms (1 cœur)", "alerte si <": "—",
                       "alerte si >": "300 ms (alarme) ; 1 000 ms (arrêt de l'automatisme)", "dégradations détectées": "—"})
    (DOSSIER_RES / "plan_suivi.json").write_text(json.dumps(plan_suivi, ensure_ascii=False, indent=1), encoding="utf-8")
    tp.tableau(plan_suivi, mo)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Grandeurs qui demandent un contrôle humain.** Chaque jour, un opérateur vérifie 50 images tirées au hasard
    parmi celles **sans alerte**, et toutes les alertes d'un poste :

    | Grandeur | Référence (test) | Seuil d'alerte | Action |
    |---|---|---|---|
    | Défauts manqués parmi les images vérifiées sans alerte | rappel de test (section 7) | plus de 2 défauts manqués sur 50 images en une semaine | analyse des images, réannotation, réentraînement |
    | Part des alertes confirmées par l'opérateur | précision des boîtes au test | baisse de plus de 15 points sur une semaine | relever le seuil ou réentraîner |
    | Type corrigé par l'opérateur | accuracy du type au test | plus de 5 % des alertes corrigées sur une semaine | vérifier un nouveau type de défaut |

    **Réentraînement** : tous les trimestres avec les images corrigées par les opérateurs, ou dès qu'une alerte
    ci-dessus se déclenche deux semaines de suite. Le nouveau modèle ne remplace l'ancien qu'après une mesure
    sur un jeu de test figé, avec la même règle de coût.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Analyse

    **Choix sur la validation.** YOLO donne le type de l'image aussi bien que le classifieur de la brique 1
    (98,3 % tous les deux, 2 erreurs sur 120) : le système est un détecteur seul. La référence réentraînée sur
    les 1 080 images d'entraînement atteint 97,5 % sur le type (C = 10) : sur le **type**, elle est presque au
    niveau du deep learning ; c'est la **localisation** qui la sépare (rappel 41 % contre 91 %).

    **Cadence.** Sur l'i5-12400F, YOLOv8n à 320 px traite une image en 14,5 ms avec 8 threads et 31,4 ms sur un seul
    cœur (95e centile 35,9 ms) : **près de 30 fois sous le budget d'une seconde**, même sur un cœur. La référence
    classique prend 28 à 29 ms. La cadence n'est donc pas un problème, et un PC de bureau sans GPU suffit.

    **Optimisation.** L'export TorchScript ne fait rien gagner (16,3 ms contre 14,5 ms, résultats identiques) :
    Ultralytics fusionne déjà les couches, et TorchScript n'apporte pas de compilation sur CPU. La réduction de
    résolution est efficace : 224 px divise le temps sur un cœur par 1,65 (19,0 ms contre 31,4 ms). Sur la
    validation, elle perd 3,8 points de rappel mais réduit les fausses alertes (1,48 par image contre 2,24) ; le coût
    passe de 499 à 508 (+1,8 %), la règle fixée à l'avance la retient. **Sur le test, la perte est plus forte que
    prévu** : coût 2 986 contre 2 673 pour 320 px (+11,7 %), rappel 85,3 % contre 91,2 %. La validation de
    120 images a sous-estimé la perte. Nous ne changeons pas le choix après coup (ce serait régler sur le test),
    mais nous le signalons : puisque la cadence est tenue à 320 px, l'optimisation n'est pas nécessaire sur ce
    PC ; elle ne l'est que pour un matériel plus faible ou plusieurs caméras par PC.

    **Test : le deep learning apporte-t-il quelque chose ?** Oui, nettement, sur la localisation : rappel de
    **85,3 %** contre **35,1 %** pour la référence, coût **2 986 contre 9 953** (3,3 fois moins), F1 0,695 contre 0,394,
    pour une accuracy du type de 95,0 % contre 92,2 %. La référence a moins de fausses alertes par image (1,04 contre
    1,44) parce qu'elle trouve moins de choses : elle oublie 65 % des défauts.

    **Où il se trompe.** Le `crazing` est le point faible : rappel 60,8 % (93 défauts oubliés sur 237, AP@0,5 de
    0,41), puis le `rolled-in_scale` (80,6 %). Ce sont des textures diffuses, sans contour net, que l'annotation
    découpe de façon assez arbitraire (brique 2, section 8). `patches`, `scratches` et `inclusion` dépassent 90 %.
    Le type de l'image est juste à 90 % pour `crazing` et `inclusion`, 93 % pour `patches`, 99-100 % pour les
    trois autres. (Le type d'une image est celui de la majorité de ses défauts annotés : quelques images contiennent
    des défauts de plusieurs types, d'où des effectifs par type qui ne valent pas exactement 100.)

    **Robustesse.** Le système résiste à l'exposition (sous-exposition : rappel 84,4 % au lieu de 87,5 %), mais
    **pas au flou ni au bruit** : avec un flou léger, rappel 57,8 % et type juste 65 % ; avec un bruit de 12 niveaux
    de gris, rappel 29,7 % et type juste 38 %. NEU-DET a été photographié dans des conditions stables, et
    l'entraînement ne contenait ni flou ni bruit. Le plan de suivi détecte ces deux dégradations (la confiance
    moyenne et le nombre de boîtes sortent de leur plage), mais il faudra soit garantir la qualité d'image (optique,
    éclairage, nettoyage), soit réentraîner avec ces dégradations en augmentation.

    **Ce qui n'est pas mesuré.** Toutes les images NEU-DET contiennent un défaut : le taux de fausses alertes sur
    une **tôle saine**, le cas le plus fréquent sur la ligne, est inconnu. 1,44 fausse alerte par image de défaut
    compte aussi des boîtes en plus sur des zones réellement défectueuses ; sur une tôle saine, le chiffre peut être
    très différent. C'est la première chose à mesurer avant tout déploiement.

    ## 11. Fiche de décision du système

    | Rubrique | Réponse |
    |---|---|
    | Problème métier | Repérer et nommer les défauts de surface des tôles, à une image par seconde, sur un PC sans GPU |
    | Référence classique et son score (test) | Écart au fond local + SVM HOG/LBP réentraîné : type juste 92,2 %, rappel 35,1 %, coût 9 953 |
    | Modèle retenu et pourquoi | YOLOv8n seul, 224 px (règle de la section 4) : il localise et nomme, rappel 2,4 fois meilleur |
    | Métrique principale et score (test) | Coût $10 \times$ oublis $+$ fausses alertes (IoU 0,3) : 2 986 ; rappel 85,3 %, 1,44 fausse alerte par image, type juste 95,0 %, mAP@0,5 0,748 à 320 px |
    | Seuil retenu et justification | Confiance 0,10 : coût minimal sur la validation si un oubli vaut 10 fausses alertes (à valider avec l'usine) |
    | Coût (annotation, entraînement, inférence) | 1 080 images annotées ; 18 min d'entraînement sur CPU ; 19 ms par image sur un cœur, 12 ms sur 8 threads |
    | Principaux cas d'échec | `crazing` (rappel 61 %), `rolled-in_scale` (81 %) ; images floues ou bruitées |
    | Le deep learning est-il justifié ici ? | Oui : 3,3 fois moins coûteux que la référence, au même temps de traitement |
    | Déployable en l'état ? | Sous conditions : mesurer d'abord les fausses alertes sur des tôles saines, garantir la qualité d'image, valider le rapport de coût, et commencer en aide à l'opérateur (pas en tri automatique) |
    """)
    return


if __name__ == "__main__":
    app.run()
