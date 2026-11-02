import marimo

__generated_with = "0.25.0"
app = marimo.App(
    width="medium",
    app_title="Usine 4.0 - Brique 1 : type de défaut",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import json
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import torch.nn as nn
    from skimage.feature import hog, local_binary_pattern
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    # Le dossier outils/ est à la racine du dépôt, un niveau au-dessus de projet/.
    sys.path.insert(0, str(Path(mo.notebook_dir()).parent / "outils"))
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    # Résultats sauvegardés avec le projet (projet/ est versionné, cache/ et sorties/ ne le sont pas)
    DOSSIER_RES = Path(mo.notebook_dir()) / "resultats_brique1"
    DOSSIER_RES.mkdir(exist_ok=True)
    return (
        DOSSIER_RES,
        LogisticRegression,
        SVC,
        StandardScaler,
        hog,
        json,
        local_binary_pattern,
        make_pipeline,
        mo,
        nn,
        np,
        plt,
        time,
        torch,
        tp,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projet Usine 4.0 — Brique 1 : reconnaître le type d'un défaut de surface

    **Groupe :** ... · **Membres :** ...

    Première brique du projet, dans la suite de l'étape 11 du TD 1. Elle compare, **sur la validation
    uniquement**, une baseline sans deep learning et plusieurs façons d'adapter EfficientNet-B0. Le jeu de test
    (100 images par type) est tiré à part par `tp.charger_neu` et **n'est pas utilisé ici** : il est réservé à la
    mesure finale du système complet, une seule fois, à la fin du projet.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. La question et les données

    **Question métier :** à partir de la photo d'une zone de tôle contenant un défaut, dire de quel type de défaut
    il s'agit, parmi les 6 types de NEU-DET (crazing, inclusion, patches, pitted surface, rolled-in scale,
    scratches). La localisation sera traitée dans la brique 2.

    **Données :** NEU-DET, 1800 images 200 x 200 en niveaux de gris, 300 par type. Découpage commun du projet
    (`tp.charger_neu`, graine 0, identique à `tp.decoupage_neu()`) : pour chaque type, 100 images de **test**
    tirées en premier, puis 20 de **validation**, puis l'entraînement parmi les 180 restantes. Contrainte de
    l'étude : **30 images annotées par type** pour l'entraînement (10 et 100 à la section 5). Le test ne bouge
    pas quand on change le nombre d'images d'entraînement.
    """)
    return


@app.cell
def _(mo, tp):
    # Le test est chargé par la fonction (il fait partie de son résultat), mais il n'est utilisé nulle part dans
    # ce notebook : on ne garde que sa taille, pour vérification.
    (img_tr, y_tr, img_va, y_va, _img_te, _y_te,
     noms) = tp.charger_neu(n_train_par_classe=30, n_val_par_classe=20, n_test_par_classe=100)
    n_test_reserve = len(_y_te)
    mo.md(f"Entraînement : **{len(img_tr)}** images · validation : **{len(img_va)}** · "
          f"test réservé (non utilisé ici) : **{n_test_reserve}** · types : {', '.join(noms)}")
    return img_tr, img_va, noms, y_tr, y_va


@app.cell
def _(img_tr, noms, np, tp, y_tr):
    _idx = [int(np.flatnonzero(np.asarray(y_tr) == c)[0]) for c in range(len(noms))]
    _ds = tp.DatasetImages([img_tr[i] for i in _idx], [y_tr[i] for i in _idx], transform=lambda x: x)
    tp.grille([_ds.image_brute(i) for i in range(len(_idx))], [noms[y_tr[i]] for i in _idx], n_col=6, taille=2.0)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. La baseline classique

    Au TD 1, la baseline était HOG + histogrammes de couleur. Sur des images en niveaux de gris, les trois
    histogrammes de couleur sont identiques : il ne reste qu'un histogramme d'intensité. Les défauts NEU se
    distinguent surtout par leur **texture** ; on ajoute donc un descripteur de texture, le **LBP** (*local
    binary patterns*, motifs binaires locaux) en version « uniforme », à trois échelles (rayon 1, 2 et 3).

    Trois jeux de descripteurs sont comparés, chacun avec un SVM à noyau RBF dont le C est choisi sur la
    validation parmi 0,1, 1, 10 et 100 : le choix du descripteur **et** de C se font sur la validation.
    """)
    return


@app.cell
def _(hog, local_binary_pattern, np):
    def descripteurs_td1(image):
        """Baseline du TD 1 : HOG (1764) + 3 histogrammes de couleur de 16 intervalles (48)."""
        rgb = np.asarray(image.convert("RGB").resize((128, 128)))
        v_hog = hog(rgb.mean(axis=2) / 255.0, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
        histos = [np.histogram(rgb[..., c], bins=16, range=(0, 256))[0] for c in range(3)]
        return np.concatenate([v_hog] + [h / h.sum() for h in histos])

    def descripteurs_texture(image):
        """LBP uniforme à 3 échelles (10 + 18 + 26 = 54 valeurs) + histogramme d'intensité (16), sur l'image 200 x 200."""
        gris = np.asarray(image.convert("L"))  # entiers 0-255, comme le recommande skimage pour le LBP
        parties = []
        for P, R in ((8, 1), (16, 2), (24, 3)):
            lbp = local_binary_pattern(gris, P, R, method="uniform")  # valeurs entières de 0 à P + 1
            h, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2))
            parties.append(h / h.sum())
        h, _ = np.histogram(gris, bins=16, range=(0, 256))
        parties.append(h / h.sum())
        return np.concatenate(parties)

    def descripteurs_hog_texture(image):
        """HOG du TD 1 (1764) + LBP multi-échelle + intensité (70)."""
        return np.concatenate([descripteurs_td1(image)[:1764], descripteurs_texture(image)])

    DESCRIPTEURS = {"HOG + couleur (TD 1)": descripteurs_td1, "LBP + intensité": descripteurs_texture,
                    "HOG + LBP + intensité": descripteurs_hog_texture}
    return (DESCRIPTEURS,)


@app.cell
def _(SVC, StandardScaler, make_pipeline, np):
    def regler_svm(f_tr, y_tr_, f_va, y_va_, grille_C=(0.1, 1, 10, 100)):
        """Entraîne un SVM RBF pour chaque C et garde celui qui a la meilleure accuracy de validation."""
        meilleur = None
        for C in grille_C:
            svm = make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf")).fit(f_tr, y_tr_)
            acc = float(np.mean(svm.predict(f_va) == np.asarray(y_va_)))
            if meilleur is None or acc > meilleur[0]:
                meilleur = (acc, C, svm)
        return meilleur
    return (regler_svm,)


@app.cell
def _(DESCRIPTEURS, img_tr, img_va, mo, np, regler_svm, time, tp, y_tr, y_va):
    _ds_tr = tp.DatasetImages(img_tr, y_tr, transform=lambda x: x)
    _ds_va = tp.DatasetImages(img_va, y_va, transform=lambda x: x)
    resultats_baseline = []
    for _nom, _f in DESCRIPTEURS.items():
        _t = time.perf_counter()
        _f_tr = np.stack([_f(_ds_tr.image_brute(i)) for i in range(len(_ds_tr))])
        _f_va = np.stack([_f(_ds_va.image_brute(i)) for i in range(len(_ds_va))])
        _ms = (time.perf_counter() - _t) / (len(_f_tr) + len(_f_va)) * 1000
        _acc, _C, _ = regler_svm(_f_tr, y_tr, _f_va, y_va)
        resultats_baseline.append({"méthode": f"{_nom} + SVM", "C retenu": _C, "accuracy validation": round(_acc, 3),
                                   "dimension": _f_tr.shape[1], "ms / image (descripteurs)": round(_ms, 1)})
    meilleure_baseline = max(resultats_baseline, key=lambda r: r["accuracy validation"])
    mo.vstack([tp.tableau(resultats_baseline, mo),
               mo.md(f"Baseline retenue (sur la validation) : **{meilleure_baseline['méthode']}**, "
                     f"C = {meilleure_baseline['C retenu']}.")])
    return meilleure_baseline, resultats_baseline


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. L'approche par deep learning

    NEU est dans la case « peu de données, domaine éloigné d'ImageNet » de la grille du cours. Trois pistes,
    toutes comparées sur la même validation :

    1. **Feature extraction** : EfficientNet-B0 pré-entraîné, vecteur final de 1280 valeurs, régression logistique.
    2. **Activations plus basses** (piste de CS231n) : sortie de `features[:6]` (192 canaux à 7 x 7 en 224 px),
       moyennée spatialement, puis régression logistique ; on essaie aussi `features[:5]` (112 canaux). Les
       features basses décrivent des textures, moins spécifiques aux objets d'ImageNet.
    3. **Fine-tuning** en ne dégelant que peu d'étages (0, 1 puis 2), avec la même boucle qu'au TD 1.

    Pour les pistes 1 et 2, le C de la régression logistique est choisi sur la validation parmi 0,1, 0,5 et 1.
    """)
    return


@app.cell
def _(nn, torch):
    class ActivationsMoyennees(nn.Module):
        """Les n premiers étages de `features` d'EfficientNet-B0, puis une moyenne spatiale : un vecteur par image."""

        def __init__(self, modele, n_etages):
            super().__init__()
            self.corps = modele.features[:n_etages]

        def forward(self, x):
            return torch.flatten(nn.functional.adaptive_avg_pool2d(self.corps(x), 1), 1)

    def retirer_tete(modele):
        """Copie du TODO 1 du TD 1 : la tête d'EfficientNet (torchvision) s'appelle `classifier`."""
        modele.classifier = nn.Identity()
        return modele
    return ActivationsMoyennees, retirer_tete


@app.cell
def _(ActivationsMoyennees, img_tr, img_va, retirer_tete, tp, y_tr, y_va):
    def calculer_embeddings(images_tr, etiquettes_tr, images_va, etiquettes_va, suffixe):
        """Embeddings des trois variantes (mis en cache dans cache/, recalculés s'ils manquent)."""
        variantes = {
            "EfficientNet-B0, vecteur final (1280)": lambda: retirer_tete(tp.charger_modele("efficientnet_b0")),
            "EfficientNet-B0, features[:6] moyennées (192)": lambda: ActivationsMoyennees(tp.charger_modele("efficientnet_b0"), 6),
            "EfficientNet-B0, features[:5] moyennées (112)": lambda: ActivationsMoyennees(tp.charger_modele("efficientnet_b0"), 5),
        }
        transfo = tp.transformation(224)
        ds_tr = tp.DatasetImages(images_tr, etiquettes_tr, transfo)
        ds_va = tp.DatasetImages(images_va, etiquettes_va, transfo)
        sortie = {}
        for k, (nom, construire) in enumerate(variantes.items()):
            cle = f"brique1_emb_{k}_{suffixe}"
            cache = tp.charger_cache(cle)
            if cache is None:
                m = construire().eval()
                tp.sauver_cache(cle, tr=tp.extraire_embeddings(m, ds_tr), va=tp.extraire_embeddings(m, ds_va))
                cache = tp.charger_cache(cle)
            sortie[nom] = cache
        return sortie

    embeddings_30 = calculer_embeddings(img_tr, y_tr, img_va, y_va, "n30")
    return calculer_embeddings, embeddings_30


@app.cell
def _(LogisticRegression, StandardScaler, make_pipeline, np):
    def regler_logistique(e_tr, y_tr_, e_va, y_va_, grille_C=(0.1, 0.5, 1.0)):
        """Régression logistique sur embeddings standardisés ; C choisi sur la validation."""
        meilleur = None
        for C in grille_C:
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=C)).fit(e_tr, y_tr_)
            acc = float(np.mean(clf.predict(e_va) == np.asarray(y_va_)))
            if meilleur is None or acc > meilleur[0]:
                meilleur = (acc, C, clf)
        return meilleur
    return (regler_logistique,)


@app.cell
def _(embeddings_30, mo, regler_logistique, tp, y_tr, y_va):
    resultats_fe = []
    for _nom, _e in embeddings_30.items():
        _acc, _C, _ = regler_logistique(_e["tr"], y_tr, _e["va"], y_va)
        resultats_fe.append({"méthode": f"{_nom} + régression logistique", "C retenu": _C,
                             "accuracy validation": round(_acc, 3)})
    tp.tableau(resultats_fe, mo)
    return (resultats_fe,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Fine-tuning (0, 1 puis 2 étages dégelés)

    Mêmes fonctions qu'au TD 1 (recopiées : les fonctions d'un TD ne s'importent pas), en 224 px (les images
    font 200 px), 10 époques, LR tête 3e-3, LR backbone 3e-4, `label_smoothing=0.1`, graine 0. Avec 180 images,
    une époque ne compte que 6 lots. On garde le modèle de la **dernière** époque, sans choisir l'époque sur
    la validation. Les résultats et les poids du meilleur modèle sont enregistrés dans
    `projet/resultats_brique1/` ; supprimez ce dossier pour tout réentraîner.
    """)
    return


@app.function
def geler_backbone(modele, n_etages_degeles):
    """Gèle tout sauf les n derniers étages de modele.features et modele.classifier (TODO 3 du TD 1)."""
    for p in modele.parameters():
        p.requires_grad = False
    if n_etages_degeles > 0:
        for p in modele.features[-n_etages_degeles:].parameters():
            p.requires_grad = True
    for p in modele.classifier.parameters():
        p.requires_grad = True
    return modele


@app.function
def entrainer_une_epoque(modele, chargeur, optimiseur, critere, appareil):
    """Une époque ; renvoie la perte moyenne sur les exemples (TODO 5 du TD 1)."""
    modele.train()
    somme, n = 0.0, 0
    for x, y in chargeur:
        x, y = x.to(appareil), y.to(appareil)
        optimiseur.zero_grad()
        perte = critere(modele(x), y)
        perte.backward()
        optimiseur.step()
        somme += perte.item() * len(y)
        n += len(y)
    return float(somme / n)


@app.cell
def _(torch):
    def creer_optimiseur(modele, lr_tete, lr_backbone):
        """AdamW, un learning rate pour la tête et un autre, plus faible, pour le backbone dégelé (TODO 4 du TD 1)."""
        tete = [p for p in modele.classifier.parameters() if p.requires_grad]
        ids = {id(p) for p in tete}
        backbone = [p for p in modele.parameters() if p.requires_grad and id(p) not in ids]
        groupes = [{"params": tete, "lr": lr_tete}] + ([{"params": backbone, "lr": lr_backbone}] if backbone else [])
        return torch.optim.AdamW(groupes, weight_decay=1e-4)
    return (creer_optimiseur,)


@app.cell
def _(
    DOSSIER_RES,
    creer_optimiseur,
    img_tr,
    img_va,
    json,
    mo,
    nn,
    noms,
    np,
    torch,
    tp,
    y_tr,
    y_va,
):
    def construire_effnet():
        m = tp.charger_modele("efficientnet_b0")
        m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, len(noms)))
        return m

    _suffixe = "_test" if tp.MODE_TEST else ""  # le mode test (poids aléatoires) n'écrase pas les vrais résultats
    _fichier = DOSSIER_RES / f"finetuning_validation{_suffixe}.json"
    _poids = DOSSIER_RES / f"finetune_meilleur{_suffixe}.pt"
    if _fichier.exists() and _poids.exists():
        resultats_ft = json.loads(_fichier.read_text(encoding="utf-8"))
    else:
        _dev = tp.appareil()
        _ds_va = tp.DatasetImages(img_va, y_va, tp.transformation(224))
        resultats_ft, _meilleur = [], None
        for _n in mo.status.progress_bar([0, 1, 2], title="Fine-tuning NEU"):
            tp.fixer_graine(0)
            _ds_tr = tp.DatasetImages(img_tr, y_tr, tp.transformation(224, augmentation=True))
            _chargeur = torch.utils.data.DataLoader(_ds_tr, batch_size=32, shuffle=True, num_workers=0)
            _m = geler_backbone(construire_effnet(), _n).to(_dev)
            _opt = creer_optimiseur(_m, 3e-3, 3e-4)
            _crit = nn.CrossEntropyLoss(label_smoothing=0.1)
            _accs = []
            with tp.Chrono() as _c:
                for _ep in range(10):
                    entrainer_une_epoque(_m, _chargeur, _opt, _crit, _dev)
                    _pred, _ = tp.predire(_m, _ds_va)
                    _accs.append(round(float(np.mean(_pred == np.asarray(y_va))), 4))
            resultats_ft.append({"méthode": f"EfficientNet-B0 fine-tuné, {_n} étage(s) dégelé(s)", "étages dégelés": _n,
                                 "accuracy validation": _accs[-1], "accuracy par époque": _accs,
                                 "durée (s)": round(_c.secondes)})
            if _meilleur is None or _accs[-1] > _meilleur[0]:
                _meilleur = (_accs[-1], _n, {k: v.detach().cpu() for k, v in _m.state_dict().items()})
        torch.save({"etat": _meilleur[2], "étages dégelés": _meilleur[1]}, _poids)
        _fichier.write_text(json.dumps(resultats_ft, ensure_ascii=False, indent=1), encoding="utf-8")
    _sauv = torch.load(_poids, map_location="cpu")
    modele_ft = construire_effnet()
    modele_ft.load_state_dict(_sauv["etat"])
    modele_ft = modele_ft.to(tp.appareil()).eval()
    tp.tableau([{k: v for k, v in r.items() if k != "étages dégelés"} for r in resultats_ft], mo)
    return modele_ft, resultats_ft


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Résultats et analyse (validation)

    Toutes les méthodes : mêmes 180 images d'entraînement (30 par type), mêmes 120 images de validation
    (20 par type), même métrique. Les classes de la validation sont équilibrées : l'accuracy est lisible, mais on
    regarde aussi le score **type par type**, comme le demande le sujet. Sur 120 images, une accuracy de 90 % est
    connue à ± 5 points environ (± 1,96 · √(p(1 − p) / n)) : des écarts de 1 ou 2 points ne sont pas significatifs.
    """)
    return


@app.cell
def _(meilleure_baseline, mo, resultats_fe, resultats_ft, tp):
    tableau_validation = (
        [{"méthode": meilleure_baseline["méthode"], "accuracy validation": meilleure_baseline["accuracy validation"]}]
        + [{"méthode": r["méthode"], "accuracy validation": r["accuracy validation"]} for r in resultats_fe]
        + [{"méthode": r["méthode"], "accuracy validation": r["accuracy validation"]} for r in resultats_ft]
    )
    mo.vstack([mo.md("**Comparaison sur la validation (120 images, 30 images d'entraînement par type)**"),
               tp.tableau(tableau_validation, mo)])
    return


@app.cell
def _(img_va, mo, modele_ft, noms, np, tp, y_va):
    ds_va_ft = tp.DatasetImages(img_va, y_va, tp.transformation(224))
    pred_va_ft, _ = tp.predire(modele_ft, ds_va_ft)
    _y = np.asarray(y_va)
    _par_type = [{"type": n, "accuracy validation": round(float(np.mean(pred_va_ft[_y == c] == c)), 2),
                  "images": int(np.sum(_y == c))} for c, n in enumerate(noms)]
    _m, _fig = tp.matrice_confusion(y_va, pred_va_ft, noms, taille=4.5)
    mo.vstack([mo.md("**Meilleur modèle fine-tuné : score type par type et matrice de confusion (validation)**"),
               mo.hstack([tp.tableau(_par_type, mo), _fig], justify="start")])
    return ds_va_ft, pred_va_ft


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Combien d'images annotées faut-il ?

    On fait varier le nombre d'images d'entraînement par type (10, 30, 100) pour la baseline retenue et pour la
    meilleure piste de feature extraction, réglées à chaque fois sur la **validation** (la même, 20 images par
    type ; le test ne change pas et n'est pas utilisé). L'entraînement à 10 images est inclus dans celui à 30,
    lui-même inclus dans celui à 100.
    """)
    return


@app.cell
def _(
    DESCRIPTEURS,
    calculer_embeddings,
    meilleure_baseline,
    mo,
    np,
    plt,
    regler_logistique,
    regler_svm,
    resultats_fe,
    tp,
):
    _nom_desc = meilleure_baseline["méthode"].removesuffix(" + SVM")
    _f = DESCRIPTEURS[_nom_desc]
    _nom_fe = max(resultats_fe, key=lambda r: r["accuracy validation"])["méthode"].removesuffix(" + régression logistique")
    courbe = []
    for _n in (10, 30, 100):
        _a, _b, _c, _d, _, _, _ = tp.charger_neu(n_train_par_classe=_n, n_val_par_classe=20, n_test_par_classe=100)
        _ds_a = tp.DatasetImages(_a, _b, transform=lambda x: x)
        _ds_c = tp.DatasetImages(_c, _d, transform=lambda x: x)
        _fa = np.stack([_f(_ds_a.image_brute(i)) for i in range(len(_ds_a))])
        _fc = np.stack([_f(_ds_c.image_brute(i)) for i in range(len(_ds_c))])
        _acc_cl = regler_svm(_fa, _b, _fc, _d)[0]
        _e = calculer_embeddings(_a, _b, _c, _d, f"n{_n}")[_nom_fe]
        _acc_dl = regler_logistique(_e["tr"], _b, _e["va"], _d)[0]
        courbe.append({"images par type": _n, f"{_nom_desc} + SVM": round(_acc_cl, 3), f"{_nom_fe} + LR": round(_acc_dl, 3)})
    _fig, _ax = plt.subplots(figsize=(6, 3.4))
    _xs = [r["images par type"] for r in courbe]
    for _cle, _coul in ((f"{_nom_desc} + SVM", "tab:orange"), (f"{_nom_fe} + LR", "tab:blue")):
        _ax.plot(_xs, [r[_cle] for r in courbe], marker="o", label=_cle, color=_coul)
    _ax.set_xscale("log")
    _ax.set_xticks(_xs, [str(x) for x in _xs])
    _ax.set_xlabel("images d'entraînement par type")
    _ax.set_ylabel("accuracy de validation")
    _ax.legend(fontsize=8)
    _ax.grid(alpha=0.3)
    _fig.tight_layout()
    mo.vstack([tp.tableau(courbe, mo), _fig])
    return (courbe,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Grad-CAM sur les erreurs de validation

    Le modèle regarde-t-il bien le défaut ? Grad-CAM (TODO 7 du TD 1, recopié) sur la dernière couche
    convolutive du meilleur modèle fine-tuné, pour les erreurs de validation (jusqu'à 8) ; à défaut d'erreurs,
    pour des prédictions justes.
    """)
    return


@app.cell
def _(torch):
    def grad_cam(modele, couche, image, classe=None):
        """Carte Grad-CAM (h, w) dans [0, 1] pour `classe` (par défaut, la classe prédite)."""
        memoire = {}

        def crochet_avant(module, entree, sortie):
            memoire["A"] = sortie
            sortie.register_hook(lambda g: memoire.__setitem__("G", g))

        crochet = couche.register_forward_hook(crochet_avant)
        try:
            scores = modele(image)
            if classe is None:
                classe = int(scores[0].argmax())
            modele.zero_grad()
            scores[0, classe].backward()
        finally:
            crochet.remove()
        alpha = memoire["G"][0].mean(dim=(1, 2))
        carte = torch.relu((alpha[:, None, None] * memoire["A"][0]).sum(0)).detach().cpu()
        return ((carte - carte.min()) / (carte.max() - carte.min() + 1e-8)).numpy()
    return (grad_cam,)


@app.cell
def _(ds_va_ft, grad_cam, mo, modele_ft, noms, np, pred_va_ft, tp, y_va):
    for _p in modele_ft.parameters():
        _p.requires_grad_(True)
    _y = np.asarray(y_va)
    _erreurs = np.flatnonzero(_y != pred_va_ft)[:8]
    _idx = _erreurs if len(_erreurs) else np.flatnonzero(_y == pred_va_ft)[:4]
    _imgs, _titres = [], []
    for _i in _idx:
        _x, _ = ds_va_ft[_i]
        _carte = grad_cam(modele_ft, modele_ft.features[-1], _x[None].to(tp.appareil()))
        _imgs.append(tp.denormaliser(_x))
        _imgs.append(tp.superposer(tp.denormaliser(_x), _carte))
        _titres += [f"réel {noms[_y[_i]]}", f"prédit {noms[pred_va_ft[_i]]}"]
    mo.vstack([mo.md(f"{len(_erreurs)} erreur(s) sur {len(_y)} images de validation. Chaque paire : image, puis "
                     "Grad-CAM de la classe prédite."),
               tp.grille(_imgs, _titres, n_col=4, taille=2.2)])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6 bis. Analyse des résultats

    **Analyse des résultats de validation (exécution du 2 novembre 2026, CPU)**

    - **Baseline.** Le LBP fait progresser la baseline : HOG + couleur (TD 1) 90,8 %, LBP + intensité seuls 92,5 %
      avec 70 valeurs seulement, HOG + LBP + intensité **95,0 %** (C = 1). C'est une référence sérieuse : elle se
      trompe sur 6 images de validation sur 120.
    - **Deep learning.** Feature extraction (vecteur final) 99,2 %, activations basses `features[:5]` 99,2 %,
      `features[:6]` 98,3 % ; fine-tuning : 96,7 % (tête seule), 99,2 % (1 étage), **100 %** (2 étages), soit
      environ une minute d'entraînement chacun sur CPU. Les activations basses ne font pas mieux que le vecteur
      final ici.
    - **Limite de la mesure.** Avec 120 images de validation, 1 erreur = 0,8 point : 99,2 % et 100 % ne se
      distinguent pas (intervalle de Wilson à 95 % pour 120/120 ≈ [96,9 % ; 100 %]). La validation est **saturée**
      pour les méthodes de deep learning : elle ne permet pas de les départager, seulement de les séparer de la
      baseline (95,0 %, 6 erreurs contre 0 ou 1). Le test de 600 images, réservé, sera plus discriminant.
    - **Nombre d'images.** L'écart deep learning / baseline se réduit quand les données augmentent : 12,5 points à
      10 images par type (99,2 % contre 86,7 %), 4,2 points à 30, 3,3 points à 100 (100 % contre 96,7 %). Le
      transfert est surtout précieux quand on a très peu d'annotations, ce qui concerne les défauts rares.
    - **Grad-CAM.** Le modèle fine-tuné ne fait aucune erreur de validation : les cartes affichées sont donc des
      prédictions justes (crazing) ; elles suivent en partie les fissures sombres, mais s'étalent aussi sur la
      texture de fond. À revoir sur les erreurs du test final.

    ## 7. Fiche de décision (brique 1, état provisoire : test non encore mesuré)

    | Rubrique | Votre réponse |
    |---|---|
    | Problème métier | Dire le type d'un défaut de surface (6 types NEU-DET) à partir d'une photo, avec 30 images annotées par type |
    | Baseline classique et son score | HOG + LBP multi-échelle + histogramme d'intensité, SVM RBF (C = 1, réglé sur la validation) : 95,0 % en validation (120 images) ; test réservé |
    | Modèle retenu et pourquoi | Provisoirement EfficientNet-B0 fine-tuné, 2 étages dégelés (100 % en validation), ou la feature extraction (99,2 %), plus simple et sans entraînement du backbone : la validation ne les départage pas ; à trancher avec une validation croisée sur l'entraînement ou sur le coût d'inférence, pas sur le test |
    | Métrique principale et score obtenu | Accuracy globale et accuracy type par type (classes équilibrées) ; validation seulement ; test (600 images) à mesurer une seule fois en fin de projet |
    | Seuil ou réglage retenu, justification métier | À fixer avec les hypothèses de coût du projet (défaut non vu / fausse alerte) |
    | Coût (annotation, entraînement, inférence, matériel) | 30 images annotées par type ; CPU seul ; fine-tuning ≈ 1 min ; inférence à mesurer image par image (Jour 6) |
    | Principaux cas d'échec | Aucun sur la validation pour le modèle retenu ; la baseline commet 6 erreurs sur 120 ; à analyser sur le test |
    | Le deep learning est-il justifié ici ? | Probablement : +4 à +5 points en validation à 30 images par type, +12,5 points à 10 images ; à confirmer sur le test |
    | Déployable en l'état ? Sinon, que manque-t-il ? | Non : localisation (brique 2), mesure de cadence et optimisation (Jour 6), plan de suivi, seuils de coût, test final |
    """)
    return


if __name__ == "__main__":
    app.run()
