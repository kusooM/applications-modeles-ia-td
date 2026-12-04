"""Partie 1 : inspection des tôles (NEU-DET). Reconnaître le type d'un défaut et le localiser.

Déroulé (tous les choix sur la validation, le test une seule fois à la fin) :
1. référence sans deep learning : localisation par écart au fond local (grille de 320 réglages) et type par
   SVM sur descripteurs de texture (HOG + LBP + histogramme), réglé sur la validation ;
2. deep learning : YOLOv8n fine-tuné, qui localise et nomme ; seuil de confiance tiré de l'hypothèse de coût ;
3. découpage du problème : un classifieur séparé (embeddings pré-entraînés + régression logistique) fait-il
   mieux que le type donné par YOLO ?
4. résolution d'entrée : règle de décision fixée à l'avance (cadence et coût sur la validation) ;
5. robustesse à des images dégradées (validation) ;
6. mesure unique sur le test, globale et type par type.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import commun as c
from commun import tp

TAILLES = (320, 256, 224)  # résolutions d'entrée essayées pour YOLO (le calcul croît comme leur carré)
DEGRADATIONS = ["aucune", "flou", "sous-exposition", "surexposition", "bruit"]


# ----------------------------------------------------------------------------------------------------------------
# Référence sans deep learning
# ----------------------------------------------------------------------------------------------------------------
def descripteurs_texture(chemin) -> np.ndarray:
    """HOG (image réduite à 128 x 128) + LBP uniforme à 3 échelles + histogramme d'intensité.
    Les tôles sont en niveaux de gris : la texture et les contours sont la seule information."""
    gris = np.asarray(Image.open(chemin).convert("L"))
    petit = np.asarray(Image.open(chemin).convert("L").resize((128, 128))) / 255.0
    parties = [hog(petit, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))]
    for P, R in ((8, 1), (16, 2), (24, 3)):
        h, _ = np.histogram(local_binary_pattern(gris, P, R, method="uniform"), bins=P + 2, range=(0, P + 2))
        parties.append(h / h.sum())
    h, _ = np.histogram(gris, bins=16, range=(0, 256))
    parties.append(h / h.sum())
    return np.concatenate(parties)


def regler_svm(f_tr, y_tr, f_va, y_va, poids_classes=None, critere=None):
    """SVM RBF ; C choisi sur la validation (accuracy par image, ou critere(y_pred) à minimiser)."""
    essais = []
    for C in (0.1, 1, 10, 100):
        svm = make_pipeline(StandardScaler(), SVC(C=C, class_weight=poids_classes)).fit(f_tr, y_tr)
        pred = svm.predict(f_va)
        score = critere(pred) if critere else -float(np.mean(pred == y_va))
        essais.append((score, C, svm))
    score, C, svm = min(essais, key=lambda e: (e[0], e[1]))
    return svm, C, [{"C": C_, "critère validation": round(-s if critere is None else s, 4)} for s, C_, _ in essais]


def ecart_au_fond(chemin, sigma):
    """Écart absolu entre l'image et son fond local (flou gaussien d'écart-type sigma pixels)."""
    gris = cv2.cvtColor(tp.lire_image_rgb(chemin), cv2.COLOR_RGB2GRAY).astype(np.float32)
    return np.abs(gris - cv2.GaussianBlur(gris, (0, 0), sigma))


def boites_ecart(ecart, k, aire, fermeture):
    """Seuil à moyenne + k écarts-types, fermeture morphologique, une boîte par composante assez grande."""
    masque = (ecart > ecart.mean() + k * ecart.std()).astype(np.uint8)
    masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, np.ones((fermeture, fermeture), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(masque)
    return [[int(x), int(y), int(x + l), int(y + h)] for x, y, l, h, a in stats[1:] if a >= aire]


def regler_localisation_reference(images_va, verites_va) -> dict:
    """Grille de 320 réglages de la localisation classique, classés par F1 sur la validation (sans le type).
    Le calcul prend quelques minutes : son résultat est sauvegardé et relu."""
    fichier = c.SAUVEGARDES / "reference_localisation_grille.json"
    if fichier.exists():
        return c.lire_json(fichier)[0]
    grille = []
    for sigma in (5, 10, 25, 50):
        ecarts = [ecart_au_fond(p, sigma) for p in images_va]
        for k in (1.0, 1.5, 2.0, 2.5, 3.0):
            for aire in (50, 150, 400, 1000):
                for fermeture in (5, 9, 15, 25):
                    vp = fp = fn = 0
                    for e, (vb, vc) in zip(ecarts, verites_va):
                        a, b, oublis, _ = c.compter([(bx, 1.0, 0) for bx in boites_ecart(e, k, aire, fermeture)],
                                                    list(vb), np.zeros(len(vc)))
                        vp, fp, fn = vp + a, fp + b, fn + len(oublis)
                    grille.append({"flou": sigma, "k": k, "aire": aire, "fermeture": fermeture, "tp": vp, "fp": fp,
                                   "fn": fn, "f1": 2 * vp / max(1, 2 * vp + fp + fn)})
    grille.sort(key=lambda r: -r["f1"])
    fichier.write_text(c.json.dumps(grille, ensure_ascii=False, indent=0), encoding="utf-8")
    return grille[0]


def systeme_reference(chemins, reglage, types_images):
    """Prédictions de la référence : boîtes par écart au fond, chacune avec le type prédit pour l'image."""
    return [[(b, 1.0, int(t)) for b in boites_ecart(ecart_au_fond(p, reglage["flou"]), reglage["k"], reglage["aire"],
                                                   reglage["fermeture"])]
            for p, t in zip(chemins, types_images)]


# ----------------------------------------------------------------------------------------------------------------
# Classifieur sur embeddings pré-entraînés (servira aussi aux défauts rares)
# ----------------------------------------------------------------------------------------------------------------
def embeddings_effnet(chemins) -> np.ndarray:
    """Embeddings (1 280 nombres) d'EfficientNet-B0 pré-entraîné sur ImageNet, sans aucun réentraînement."""
    import torch

    modele = tp.charger_modele("efficientnet_b0")
    modele.classifier = torch.nn.Identity()
    return tp.extraire_embeddings(modele, tp.DatasetImages([str(p) for p in chemins], [0] * len(chemins),
                                                           tp.transformation(224)))


def regler_logistique(e_tr, y_tr, e_va, y_va, poids_classes=None, critere=None):
    """Régression logistique sur embeddings ; C choisi sur la validation, comme pour le SVM."""
    from sklearn.linear_model import LogisticRegression

    essais = []
    for C in (0.01, 0.1, 1.0, 10.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight=poids_classes))
        m.fit(e_tr, y_tr)
        pred = m.predict(e_va)
        score = critere(m) if critere else -float(np.mean(pred == y_va))
        essais.append((score, C, m))
    score, C, m = min(essais, key=lambda e: (e[0], e[1]))
    return m, C


# ----------------------------------------------------------------------------------------------------------------
# Déroulé de la partie 1
# ----------------------------------------------------------------------------------------------------------------
def lancer(chronometrer: bool = False) -> dict:
    """Exécute la partie 1 et écrit resultats/inspection.json. Renvoie aussi les objets réutilisés ensuite."""
    config = c.preparer_neu_yolo()
    images = {p: c.images_neu(p) for p in ("train", "val", "test")}
    verites, y_img = {}, {}
    for p in images:
        verites[p], y_img[p] = c.verites_neu(images[p])
    res = {"données": {p: {"images": len(images[p]), "défauts": int(sum(len(b) for b, _ in verites[p]))}
                       for p in images},
           "hypothèse de coût": f"un défaut non signalé = {c.COUT_OUBLI_TOLE} fausses alertes"}

    # 1. Référence : localisation réglée sur la validation, type par SVM (C choisi sur la validation).
    c.journal("Partie 1 - référence : descripteurs de texture et SVM")
    reglage_loc = regler_localisation_reference(images["val"], verites["val"])
    feats = {p: np.stack([descripteurs_texture(x) for x in images[p]]) for p in images}
    svm, C_svm, grille_svm = regler_svm(feats["train"], y_img["train"], feats["val"], y_img["val"])
    type_ref = {p: svm.predict(feats[p]) for p in ("val", "test")}
    res["référence"] = {"localisation (meilleur F1 de validation)": {k: reglage_loc[k] for k in ("flou", "k", "aire", "fermeture")},
                        "SVM : C retenu": C_svm, "SVM : grille (accuracy validation)": grille_svm}

    # 2. YOLOv8n fine-tuné (réentraîné seulement si ses poids sont absents) ; seuil de coût minimal à 320 px.
    c.journal("Partie 1 - YOLOv8n : seuil de confiance choisi par le coût (validation)")
    yolo = c.entrainer_yolo(config, "yolo_complet")
    brutes_val = {t: c.predire_yolo(yolo, images["val"], t) for t in TAILLES}
    seuil, courbe = c.choisir_seuil(brutes_val[320], verites["val"], y_img["val"])
    res["seuil"] = {"retenu": seuil, "courbe validation (320 px)": courbe}

    # 3. Découpage : un classifieur séparé nomme-t-il mieux le défaut que YOLO ? (validation)
    c.journal("Partie 1 - classifieur séparé sur embeddings (validation)")
    emb = {p: embeddings_effnet(images[p]) for p in images}
    logit, C_log = regler_logistique(emb["train"], y_img["train"], emb["val"], y_img["val"])
    preds_val_320 = c.garder_au_seuil(brutes_val[320], seuil)
    b_yolo = c.bilan(preds_val_320, verites["val"], y_img["val"])
    res["découpage"] = {"YOLO seul : type image juste (validation)": b_yolo["type image juste"],
                        "classifieur EfficientNet-B0 + logistique : type image juste (validation)":
                            round(float(np.mean(logit.predict(emb["val"]) == y_img["val"])), 3),
                        "C logistique": C_log}

    # 4. Résolution d'entrée. Règle fixée avant la mesure : on garde la résolution la plus rapide sur un cœur
    # parmi celles dont le coût de validation n'augmente pas de plus de 5 % et dont l'accuracy du type ne
    # baisse pas de plus d'un point par rapport à 320 px.
    chrono = mesurer_cadence(yolo, images["val"], reglage_loc, svm) if chronometrer else \
        c.lire_json(c.SAUVEGARDES / "cadence.json")
    variantes = []
    for t in TAILLES:
        b = c.bilan(c.garder_au_seuil(brutes_val[t], seuil), verites["val"], y_img["val"])
        variantes.append({"taille": t, **{k: b[k] for k in ("type image juste", "rappel", "fausses alertes / image", "coût")},
                          **chrono[f"YOLOv8n {t} px"]})
    ref320 = variantes[0]
    admissibles = [v for v in variantes if v["coût"] <= 1.05 * ref320["coût"]
                   and v["type image juste"] >= ref320["type image juste"] - 0.01]
    taille = min(admissibles, key=lambda v: v["ms/image, 1 cœur"])["taille"]
    res["résolution"] = {"variantes (validation)": variantes, "retenue": taille,
                         "référence sans deep learning (temps)": chrono["référence"], "machine": chrono["machine"]}

    # Système retenu, et la référence, sur la validation.
    preds_val = c.garder_au_seuil(brutes_val[taille], seuil)
    preds_val_ref = systeme_reference(images["val"], reglage_loc, type_ref["val"])
    res["validation"] = {"référence": c.bilan(preds_val_ref, verites["val"], y_img["val"]),
                         "système retenu": c.bilan(preds_val, verites["val"], y_img["val"])}

    # 5. Robustesse (validation) : images dégradées, rien n'est réentraîné.
    c.journal("Partie 1 - robustesse à des images dégradées (validation)")
    rob = []
    for d in DEGRADATIONS:
        imgs = [c.degrader(cv2.imread(str(p)), d, graine=k) for k, p in enumerate(images["val"])]
        b = c.bilan(c.predire_yolo(yolo, imgs, taille, seuil), verites["val"], y_img["val"])
        rob.append({"dégradation": d, **{k: b[k] for k in ("type image juste", "rappel", "fausses alertes / image", "coût")}})
    res["robustesse (validation)"] = rob

    # 6. Mesure unique sur le test : tous les choix ci-dessus sont figés.
    c.journal("Partie 1 - mesure finale sur le test")
    preds_test = c.predire_yolo(yolo, images["test"], taille, seuil)
    preds_test_320 = c.predire_yolo(yolo, images["test"], 320, seuil)
    preds_test_ref = systeme_reference(images["test"], reglage_loc, type_ref["test"])
    res["test"] = {"référence": c.bilan(preds_test_ref, verites["test"], y_img["test"]),
                   "système retenu": c.bilan(preds_test, verites["test"], y_img["test"]),
                   "pour information : YOLOv8n à 320 px": c.bilan(preds_test_320, verites["test"], y_img["test"])}
    res["test par type"] = [{"type": n, "système retenu": c.bilan(preds_test, verites["test"], y_img["test"], classe=k),
                             "référence": c.bilan(preds_test_ref, verites["test"], y_img["test"], classe=k)}
                            for k, n in enumerate(c.NEU_CLASSES)]
    y_pred = np.array([max(p, key=lambda q: q[1])[2] if p else -1 for p in preds_test])
    res["test : matrice de confusion du type (lignes = vrai type, colonne 6 = aucune boîte)"] = [
        [int(np.sum((y_img["test"] == i) & (y_pred == (j if j < 6 else -1)))) for j in range(7)] for i in range(6)]
    carte = yolo.val(data=str(config), split="test", imgsz=taille, batch=16, workers=0, plots=False, verbose=False)
    res["test : mAP@0.5"] = round(float(carte.box.map50), 3)
    res["test : AP@0.5 par type"] = {c.NEU_CLASSES[int(k)]: round(float(carte.box.ap50[i]), 3)
                                     for i, k in enumerate(carte.box.ap_class_index)}
    c.ecrire_json("inspection.json", res)
    return {"res": res, "images": images, "verites": verites, "y_img": y_img, "feats": feats, "emb": emb,
            "reglage_loc": reglage_loc, "seuil": seuil, "taille": taille, "preds_test": preds_test,
            "preds_test_ref": preds_test_ref}


def mesurer_cadence(yolo, chemins, reglage_loc, svm, n=60, chauffe=5) -> dict:
    """Temps par image comme sur la ligne (lecture, calcul, sélection des boîtes), image par image, sur tous les
    cœurs puis sur un seul (PC de ligne plus modeste). Les temps dépendent de la machine : ils sont sauvegardés
    dans sauvegardes/cadence.json et relus, sauf si le pipeline est lancé avec --chrono."""
    import platform
    import time

    import torch

    def mesurer(traiter):
        for p in chemins[:chauffe]:
            traiter(p)
        d = []
        for p in chemins[:n]:
            t0 = time.perf_counter()
            traiter(p)
            d.append((time.perf_counter() - t0) * 1000)
        return round(float(np.mean(d)), 1), round(float(np.percentile(d, 95)), 1)

    def reference(p):
        boites_ecart(ecart_au_fond(p, reglage_loc["flou"]), reglage_loc["k"], reglage_loc["aire"], reglage_loc["fermeture"])
        svm.predict(descripteurs_texture(p)[None])

    n_max = torch.get_num_threads()
    sortie = {"machine": f"{platform.processor() or platform.machine()}, {n_max} threads, {platform.system()} {platform.release()}"}
    for nom, f in [*((f"YOLOv8n {t} px", (lambda p, t=t: c.predire_yolo(yolo, [p], t, 0.1))) for t in TAILLES),
                   ("référence", reference)]:
        ligne = {}
        for threads, cle in ((n_max, "tous les cœurs"), (1, "1 cœur")):
            torch.set_num_threads(threads)
            cv2.setNumThreads(threads)
            moyenne, p95 = mesurer(f)
            ligne[f"ms/image, {cle}"], ligne[f"p95, {cle}"] = moyenne, p95
        sortie[nom] = ligne
    torch.set_num_threads(n_max)
    cv2.setNumThreads(-1)
    (c.SAUVEGARDES / "cadence.json").write_text(c.json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    return sortie
