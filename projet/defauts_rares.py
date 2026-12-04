"""Partie 2 : les défauts rares. Que perd le système quand un type de défaut n'a que 15 images d'entraînement,
et que regagnent nos solutions ?

Type rendu rare : « inclusion » (c.CLASSE_RARE), réduit à 15 images dans l'entraînement de TOUS les modèles de
cette partie (les mêmes 15 images ; toute autre image d'entraînement contenant une inclusion est retirée).
Validation et test inchangés (20 et 100 images d'inclusion, plus les inclusions présentes dans d'autres images).

Hypothèse de coût propre à cette partie : un défaut rare doit être signalé ET nommé, car il appelle une action
spécifique (pour une inclusion : isoler la bobine et prévenir l'aciérie, l'inclusion venant de l'élaboration du
métal). Un défaut rare trouvé mais mal nommé coûte donc comme un oubli. Pour les autres types, la règle de la
partie 1 ne change pas. Coût = 10 x (défauts rares non trouvés avec le bon type) + 10 x (autres défauts oubliés)
+ fausses alertes.

Systèmes comparés, sur les mêmes images et avec les mêmes mesures :
- A. référence sans deep learning, entraînement complet (partie 1) ;
- B. référence, 15 images rares ; C. la même, classes pondérées (solution classique au déséquilibre) ;
- D. YOLOv8n, entraînement complet (système de la partie 1) ;
- E. YOLOv8n, 15 images rares : ce que l'on perd ;
- F. E + un seuil de confiance propre à la classe rare (aucun réentraînement) ;
- G. YOLOv8n réentraîné avec les 15 images rares suréchantillonnées (x12) ;
- H. E + un classifieur spécialisé : embeddings d'un réseau pré-entraîné sur ImageNet et régression logistique
     à classes pondérées ; si la probabilité « rare » d'une image dépasse p, ses boîtes sont nommées rares ;
- I. G + le même classifieur spécialisé.
Le point de fonctionnement des détecteurs est celui de la partie 1 (résolution et seuil). Les réglages propres à
chaque solution (seuil rare, C, p) sont choisis sur la validation, par le coût ci-dessus. La solution retenue est
celle de coût minimal sur la validation ; le test est mesuré une seule fois, pour tous les systèmes.
"""
from __future__ import annotations

import numpy as np

import commun as c
import defauts_rares_donnees as donnees
import inspection

RARE = c.NEU_CLASSES.index(c.CLASSE_RARE)


def cout_rare(preds, verites) -> int:
    """Coût de la partie 2 (voir l'en-tête du module)."""
    total = 0
    for p, (vb, vc) in zip(preds, verites):
        _, fp, oublis, bons = c.compter(p, list(vb), vc)
        vc = np.asarray(vc)
        rares_mal = sum(1 for j in np.flatnonzero(vc == RARE) if j not in bons)
        autres_oublies = sum(1 for j in oublis if vc[j] != RARE)
        total += c.COUT_OUBLI_TOLE * (rares_mal + autres_oublies) + fp
    return total


def mesures(preds, verites, y_img) -> dict:
    """Mesures sur la classe rare, plus le coût et quelques mesures globales."""
    r = c.bilan(preds, verites, y_img, classe=RARE)
    g = c.bilan(preds, verites, y_img)
    return {"rare : rappel": r["rappel"], "rare : rappel typé": r["rappel typé"],
            "rare : type image juste": r["type image juste"], "rare : défauts": r["défauts"],
            "autres images nommées rares": r["images d'autres types nommées rares"],
            "tous types : rappel typé": g["rappel typé"], "tous types : type image juste": g["type image juste"],
            "fausses alertes / image": g["fausses alertes / image"], "coût partie 2": cout_rare(preds, verites)}


def renommer(preds, proba_rare, p):
    """Solution H/I : si le classifieur spécialisé donne une probabilité « rare » >= p, toutes les boîtes de
    l'image sont nommées rares ; sinon les types de YOLO sont gardés."""
    return [[(b, s, RARE) for b, s, _ in pr] if q >= p else pr for pr, q in zip(preds, proba_rare)]


def lancer(p1: dict) -> dict:
    """p1 : ce que renvoie inspection.lancer() (images, vérités, descripteurs, embeddings, réglages)."""
    images, verites, y_img = p1["images"], p1["verites"], p1["y_img"]
    taille, seuil = p1["taille"], p1["seuil"]
    gardees = set(c.images_rares_gardees())
    # Entraînement réduit : la même règle que pour les jeux YOLO (commun.garder_entrainement_reduit).
    garder = np.array([c.garder_entrainement_reduit(p, gardees) for p in images["train"]])
    res = {"classe rare": c.CLASSE_RARE, "images rares gardées": sorted(gardees),
           "entraînement réduit": {"images": int(garder.sum()),
                                   "images contenant le défaut rare": int(sum(np.any(vc == RARE) for (_, vc), g in zip(verites["train"], garder) if g)),
                                   "images retirées": int((~garder).sum())},
           "validation : défauts rares": int(sum((vc == RARE).sum() for _, vc in verites["val"])),
           "test : défauts rares": int(sum((vc == RARE).sum() for _, vc in verites["test"]))}

    # Les détecteurs : D (partie 1), E et G (entraînés par defauts_rares_donnees, ou ici si leurs poids manquent).
    c.journal("Partie 2 - détecteurs entraînés avec 15 images rares")
    yolos = {"D": c.entrainer_yolo(c.preparer_neu_yolo(), "yolo_complet"),
             "E": c.entrainer_yolo(donnees.preparer_jeu("rare15"), "yolo_rare15"),
             "G": c.entrainer_yolo(donnees.preparer_jeu("rare15_surech"), "yolo_rare15_surech")}
    # Prédictions brutes (seuil très bas), filtrées ensuite : seuil de la partie 1, ou seuil propre à la classe rare.
    brutes = {(k, p): c.predire_yolo(m, images[p], taille, 0.01) for k, m in yolos.items() for p in ("val", "test")}

    # Références classiques. B : SVM sur l'entraînement réduit, C choisi comme en partie 1 (accuracy de validation).
    # C : classes pondérées (chaque image rare compte 12 fois plus), C choisi par le coût de la partie 2.
    c.journal("Partie 2 - références et solutions, réglées sur la validation")
    f, ftr, ytr = p1["feats"], p1["feats"]["train"][garder], y_img["train"][garder]

    def systeme_svm(svm, p):
        return inspection.systeme_reference(images[p], p1["reglage_loc"], svm.predict(f[p]))

    svm_A = inspection.regler_svm(f["train"], y_img["train"], f["val"], y_img["val"])[0]
    svm_B, C_B, _ = inspection.regler_svm(ftr, ytr, f["val"], y_img["val"])
    svm_C, C_C, _ = inspection.regler_svm(ftr, ytr, f["val"], y_img["val"], poids_classes="balanced",
                                          critere=lambda pred: cout_rare(inspection.systeme_reference(
                                              images["val"], p1["reglage_loc"], pred), verites["val"]))

    # F : seuil propre à la classe rare, sur le détecteur E.
    grille_rare = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10]
    essais_F = {s: cout_rare(c.garder_au_seuil(brutes[("E", "val")], seuil, {RARE: s}), verites["val"]) for s in grille_rare}
    seuil_rare = min(essais_F, key=lambda s: (essais_F[s], -s))

    # H et I : classifieur spécialisé sur embeddings pré-entraînés, entraîné sur l'entraînement réduit.
    e = p1["emb"]
    essais_HI = {}
    for C_ in (0.01, 0.1, 1.0):
        clf = inspection.make_pipeline(inspection.StandardScaler(), _logistique(C_)).fit(e["train"][garder], ytr)
        proba_val = clf.predict_proba(e["val"])[:, RARE]
        for base in ("E", "G"):
            preds = c.garder_au_seuil(brutes[(base, "val")], seuil)
            for p_ in (0.3, 0.5, 0.7, 0.9):
                essais_HI[(base, C_, p_)] = (cout_rare(renommer(preds, proba_val, p_), verites["val"]), clf)
    reglage_H = min((k for k in essais_HI if k[0] == "E"), key=lambda k: (essais_HI[k][0], -k[2]))
    reglage_I = min((k for k in essais_HI if k[0] == "G"), key=lambda k: (essais_HI[k][0], -k[2]))
    proba = {k: {p: essais_HI[k][1].predict_proba(e[p])[:, RARE] for p in ("val", "test")} for k in (reglage_H, reglage_I)}

    def systemes(p):
        """Les prédictions de chaque système sur la partie p (val ou test), réglages figés."""
        return {"A. référence, entraînement complet": systeme_svm(svm_A, p),
                "B. référence, 15 images rares": systeme_svm(svm_B, p),
                "C. référence, 15 images rares, classes pondérées": systeme_svm(svm_C, p),
                "D. YOLOv8n, entraînement complet": c.garder_au_seuil(brutes[("D", p)], seuil),
                "E. YOLOv8n, 15 images rares": c.garder_au_seuil(brutes[("E", p)], seuil),
                "F. E + seuil propre à la classe rare": c.garder_au_seuil(brutes[("E", p)], seuil, {RARE: seuil_rare}),
                "G. YOLOv8n, 15 images rares suréchantillonnées": c.garder_au_seuil(brutes[("G", p)], seuil),
                "H. E + classifieur spécialisé": renommer(c.garder_au_seuil(brutes[("E", p)], seuil), proba[reglage_H][p], reglage_H[2]),
                "I. G + classifieur spécialisé": renommer(c.garder_au_seuil(brutes[("G", p)], seuil), proba[reglage_I][p], reglage_I[2])}

    val = {n: mesures(pr, verites["val"], y_img["val"]) for n, pr in systemes("val").items()}
    solutions = [n for n in val if n[0] in "FGHI"]
    retenue = min(solutions, key=lambda n: val[n]["coût partie 2"])
    res["réglages (validation)"] = {"SVM B : C": C_B, "SVM C : C": C_C, "F : seuil rare": seuil_rare,
                                    "F : coût selon le seuil rare": essais_F,
                                    "H : C, p": reglage_H[1:], "I : C, p": reglage_I[1:],
                                    "H, I : meilleur coût de validation selon p (C retenu)": {
                                        f"{k[0]}, p = {k[2]}": v[0] for k, v in essais_HI.items() if k[1] == reglage_H[1]},
                                    "H : images renommées rares (validation, test)": [
                                        int(np.sum((proba[reglage_H][p] >= reglage_H[2]) & np.array([len(x) > 0 for x in
                                            c.garder_au_seuil(brutes[("E", p)], seuil)]))) for p in ("val", "test")]}
    res["validation"] = val
    res["solution retenue (validation)"] = retenue

    c.journal("Partie 2 - mesure finale sur le test")
    preds_test = systemes("test")
    res["test"] = {n: mesures(pr, verites["test"], y_img["test"]) for n, pr in preds_test.items()}
    # Vers quels types partent les images rares de test mal nommées, pour E et pour la solution retenue ?
    sel = np.flatnonzero(y_img["test"] == RARE)
    for n in ("E. YOLOv8n, 15 images rares", retenue):
        yp = np.array([max(p, key=lambda q: q[1])[2] if p else -1 for p in preds_test[n]])[sel]
        res.setdefault("test : type donné aux images rares", {})[n] = {
            ("aucune boîte" if k < 0 else c.NEU_CLASSES[k]): int(np.sum(yp == k)) for k in range(-1, 6) if np.sum(yp == k)}
    for k, d in (("E", "yolo_rare15"), ("G", "yolo_rare15_surech")):
        res.setdefault("durée d'entraînement (min)", {})[k] = round(float((c.SAUVEGARDES / f"{d}_duree_s.txt").read_text()) / 60)
    c.ecrire_json("defauts_rares.json", res)
    return res


def _logistique(C):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
