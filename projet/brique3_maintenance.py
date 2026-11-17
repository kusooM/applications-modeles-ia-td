import marimo

__generated_with = "0.25.1"
app = marimo.App(
    width="medium",
    app_title="Usine 4.0 - Brique 3 : maintenance des pompes",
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

    # Le dossier outils/ est à la racine du dépôt, un niveau au-dessus de projet/.
    sys.path.insert(0, str(Path(mo.notebook_dir()).parent / "outils"))
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    # Résultats sauvegardés avec le projet (projet/ est versionné, cache/ et sorties/ ne le sont pas)
    DOSSIER_RES = Path(mo.notebook_dir()) / "resultats_brique3"
    DOSSIER_RES.mkdir(exist_ok=True)
    return DOSSIER_RES, json, mo, nn, np, plt, time, torch, tp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projet Usine 4.0 — Brique 3 (volet au choix) : anticiper les pannes des pompes

    **Groupe :** ... · **Membres :** ...

    Volet « maintenance » du projet, dans la suite de l'étape 9 du TD 3. Second besoin de la même usine : à
    partir des capteurs d'une pompe (jeu SKAB), lever une alerte quand son comportement devient anormal, avant
    la panne. Tous les réglages se font sur des expériences de **validation** ; les expériences de **test** ne
    servent qu'une fois, à la section 7, une fois tous les choix figés.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. La question, les données et les hypothèses de coût

    **Données.** SKAB : 34 expériences sur un banc de pompe à eau (16 `valve1`, 4 `valve2`, 14 `other`), 8 capteurs
    (vibrations, courant, pression, températures, tension, débit) à une mesure par seconde. Dans chaque
    expérience, les expérimentateurs provoquent **une** vraie anomalie (fermeture de vanne, etc.), étiquetée.

    **Découpage par expérience** (et non par instant : deux secondes voisines d'une même expérience se
    ressemblent trop pour séparer entraînement et test). Dans chaque groupe, les expériences sont rangées par
    numéro ; l'expérience de rang $r$ va en **test** si $r \bmod 4 = 3$, en **validation** si $r \bmod 4 = 1$,
    sinon en **entraînement**. Soit environ 50 % / 25 % / 25 %, et les trois groupes sont représentés partout.

    **Calibration par expérience (protocole B du TD 3).** Le TD 3 a montré qu'un « normal » appris sur un
    enregistrement séparé (`anomaly-free`) se transporte mal d'une expérience à l'autre. Au démarrage de chaque
    pompe, on suppose donc ses **400 premières secondes** normales : elles servent à calculer la moyenne et
    l'écart-type de chaque capteur pour cette pompe, sans regarder aucune étiquette. Les alertes ne sont évaluées
    qu'après ces 400 s. Exception connue, gardée telle quelle car c'est un cas réaliste : dans `other/1`,
    l'anomalie commence dès 104 s, la calibration est donc faite sur une pompe déjà anormale.

    **Hypothèses de coût** (à faire valider par l'usine) :

    - une **panne non anticipée** (anomalie sans aucune alerte pendant son déroulement) : arrêt de la ligne et
      réparation, environ **10 000 €** ;
    - une **fausse alerte** (un épisode d'alerte pendant un fonctionnement normal) : déplacement d'un technicien
      et contrôle, environ **200 €**.

    Un oubli coûte donc **50 fausses alertes**. Le coût à minimiser est $50 \times \text{oublis} +
    \text{épisodes de fausse alerte}$. On suit aussi le **délai de détection** (secondes entre le début de
    l'anomalie et la première alerte).
    """)
    return


@app.cell
def _(mo, np, tp):
    skab = tp.charger_skab()
    CAPTEURS = tp.SKAB_CAPTEURS
    CALIBRATION = 400  # secondes supposées normales au démarrage de chaque pompe

    # Découpage par expérience : rang r dans son groupe -> test si r % 4 == 3, validation si r % 4 == 1.
    experiences = {"train": [], "val": [], "test": []}
    for _groupe in ("valve1", "valve2", "other"):
        for _r, _df in enumerate(skab[_groupe]):
            _partie = "test" if _r % 4 == 3 else "val" if _r % 4 == 1 else "train"
            experiences[_partie].append({"nom": f"{_groupe}/{_r}", "valeurs": _df[CAPTEURS].to_numpy(np.float32),
                                         "anomalie": _df["anomaly"].to_numpy().astype(int)})
    _lignes = [{"partie": p, "expériences": len(l), "secondes": sum(len(e["anomalie"]) for e in l),
                "part de secondes anormales": round(float(np.mean(np.concatenate([e["anomalie"] for e in l]))), 3),
                "noms": ", ".join(e["nom"] for e in l)} for p, l in experiences.items()]
    tp.tableau(_lignes, mo)
    return CALIBRATION, CAPTEURS, experiences


@app.cell
def _(CALIBRATION, np):
    def calibrer(valeurs):
        """Normalise une expérience avec la moyenne et l'écart-type de ses CALIBRATION premières secondes."""
        ref = valeurs[:CALIBRATION]
        return (valeurs - ref.mean(0)) / (ref.std(0) + 1e-6)

    def fenetres_finissant_en(serie, T):
        """Toutes les fenêtres de longueur T ; la fenêtre i se termine à l'instant i + T - 1 (détection en ligne)."""
        return np.stack([serie[i:i + T] for i in range(len(serie) - T + 1)])

    def fenetres_normales_train(experiences_train, T, pas=2):
        """Fenêtres d'entraînement : uniquement celles qui ne contiennent aucune seconde anormale.
        Les étiquettes des expériences d'entraînement ont le droit d'être utilisées pour ce tri."""
        sortie = []
        for e in experiences_train:
            x = calibrer(e["valeurs"])
            for i in range(0, len(x) - T + 1, pas):
                if e["anomalie"][i:i + T].sum() == 0:
                    sortie.append(x[i:i + T])
        return np.stack(sortie).astype(np.float32)
    return calibrer, fenetres_finissant_en, fenetres_normales_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Mesurer : score par seconde, métriques par seconde et par événement

    Chaque détecteur donne un **score par seconde** : celui de la fenêtre des $T$ dernières secondes. Pour choisir
    les réglages, on utilise la **précision moyenne** (AP), qui ne dépend d'aucun seuil, calculée sur toutes les
    secondes évaluées des expériences de validation (après la calibration). Une fois le seuil fixé, on compte
    par **événement** : une anomalie est détectée si au moins une alerte tombe pendant son déroulement ; une
    fausse alerte est un **épisode** (suite de secondes consécutives en alerte) pendant un fonctionnement normal.
    Une **persistance** de $k$ secondes (alerte seulement si le score dépasse le seuil $k$ secondes de suite)
    filtre les pics isolés ; $k$ est choisi avec le seuil, sur la validation.
    """)
    return


@app.cell
def _(CALIBRATION, np):
    from sklearn.metrics import average_precision_score

    COUT_OUBLI, COUT_FAUSSE_ALERTE = 50, 1

    def masque_evaluation(n):
        """Secondes évaluées : après la période de calibration."""
        m = np.zeros(n, bool)
        m[CALIBRATION:] = True
        return m

    def ap_global(scores_par_exp, exps):
        """Précision moyenne sur toutes les secondes évaluées, toutes expériences confondues."""
        s = np.concatenate([sc[masque_evaluation(len(sc))] for sc in scores_par_exp])
        y = np.concatenate([e["anomalie"][masque_evaluation(len(e["anomalie"]))] for e in exps])
        return float(average_precision_score(y, s))

    def alertes(score, seuil, k):
        """Alerte à l'instant t si le score dépasse le seuil pendant les k dernières secondes."""
        au_dessus = (score > seuil).astype(int)
        cumul = np.convolve(au_dessus, np.ones(k, int))[:len(score)]
        return cumul >= k

    def episodes(booleens):
        """Liste des (début, fin exclue) des suites de True."""
        d = np.diff(np.r_[0, booleens.astype(int), 0])
        return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))

    def bilan_evenements(scores_par_exp, exps, seuil, k):
        """Événements détectés, oubliés, délais, épisodes de fausse alerte et coût, sur un ensemble d'expériences."""
        detectes, oublies, delais, fausses, s_normales = 0, 0, [], 0, 0
        for sc, e in zip(scores_par_exp, exps):
            m = masque_evaluation(len(sc))
            a = alertes(sc, seuil, k) & m
            y = e["anomalie"].astype(bool)
            for debut, fin in episodes(y & m):
                touche = np.flatnonzero(a[debut:fin])
                if len(touche):
                    detectes += 1
                    delais.append(int(touche[0]))
                else:
                    oublies += 1
            fausses += len(episodes(a & ~y))
            s_normales += int((m & ~y).sum())
        return {"détectés": detectes, "oubliés": oublies,
                "délai médian (s)": float(np.median(delais)) if delais else float("nan"),
                "fausses alertes": fausses, "fausses alertes / h": round(fausses / max(1, s_normales) * 3600, 2),
                "coût": COUT_OUBLI * oublies + COUT_FAUSSE_ALERTE * fausses}
    return COUT_FAUSSE_ALERTE, COUT_OUBLI, ap_global, bilan_evenements


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Les références sans deep learning, réglées sur la validation

    Trois détecteurs classiques, tous sur les mêmes fenêtres calibrées :

    - **écart maximal** : la plus grande valeur absolue, dans la fenêtre, d'un capteur calibré (combien
      d'écarts-types la pompe s'éloigne de son propre démarrage). Aucun apprentissage ;
    - **ACP** : erreur de reconstruction d'une ACP apprise sur les fenêtres normales d'entraînement, le nombre de
      composantes étant fixé par la part de variance gardée ;
    - **Isolation Forest** : arbres qui isolent les fenêtres atypiques.

    Grille de réglage : longueur de fenêtre $T \in \{16, 32, 64\}$ pour tous, variance gardée par l'ACP
    $\in \{0{,}8 ; 0{,}9 ; 0{,}95 ; 0{,}99\}$, nombre d'arbres $\in \{100, 300\}$ et part des données par arbre
    $\in \{256 \text{ fenêtres}, 100\,\%\}$ pour l'Isolation Forest. Le critère est l'AP de validation.
    """)
    return


@app.cell
def _(calibrer, fenetres_finissant_en, np):
    def scores_par_seconde(score_fenetres, experience, T):
        """Applique un détecteur (fonction : fenêtres (N, T, C) -> scores (N,)) à une expérience entière.
        Les T - 1 premières secondes, sans fenêtre complète, reçoivent le premier score calculé."""
        x = calibrer(experience["valeurs"]).astype(np.float32)
        s = score_fenetres(fenetres_finissant_en(x, T))
        return np.r_[np.full(T - 1, s[0]), s]
    return (scores_par_seconde,)


@app.cell
def _(
    DOSSIER_RES,
    ap_global,
    experiences,
    fenetres_normales_train,
    json,
    mo,
    np,
    scores_par_seconde,
    tp,
):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest

    def construire_classique(nom, reglage, X_train):
        """Ajuste un détecteur classique sur les fenêtres normales ; renvoie une fonction de score."""
        if nom == "écart maximal":
            return lambda X: np.abs(X).max(axis=(1, 2))
        plat = X_train.reshape(len(X_train), -1)
        if nom == "ACP":
            pca = PCA(reglage["variance"], random_state=0).fit(plat)
            return lambda X: ((X.reshape(len(X), -1) - pca.inverse_transform(pca.transform(X.reshape(len(X), -1)))) ** 2).mean(1)
        foret = IsolationForest(n_estimators=reglage["arbres"], max_samples=reglage["échantillons"],
                                random_state=0).fit(plat)
        return lambda X: -foret.score_samples(X.reshape(len(X), -1))

    GRILLE_CLASSIQUE = ([("écart maximal", {"T": T}) for T in (16, 32, 64)]
                        + [("ACP", {"T": T, "variance": v}) for T in (16, 32, 64) for v in (0.8, 0.9, 0.95, 0.99)]
                        + [("Isolation Forest", {"T": T, "arbres": a, "échantillons": m})
                           for T in (16, 32, 64) for a in (100, 300) for m in (256, 1.0)])

    _fichier = DOSSIER_RES / "classiques_grille_validation.json"
    if _fichier.exists():
        grille_classique = json.loads(_fichier.read_text(encoding="utf-8"))
    else:
        grille_classique = []
        for _nom, _reglage in mo.status.progress_bar(GRILLE_CLASSIQUE, title="Réglage des références"):
            _X = fenetres_normales_train(experiences["train"], _reglage["T"])
            _f = construire_classique(_nom, _reglage, _X)
            _sc = [scores_par_seconde(_f, e, _reglage["T"]) for e in experiences["val"]]
            grille_classique.append({"méthode": _nom, "réglage": _reglage, "AP validation": round(ap_global(_sc, experiences["val"]), 4)})
        _fichier.write_text(json.dumps(grille_classique, ensure_ascii=False, indent=1), encoding="utf-8")
    meilleurs_classiques = {}
    for _l in grille_classique:
        if _l["méthode"] not in meilleurs_classiques or _l["AP validation"] > meilleurs_classiques[_l["méthode"]]["AP validation"]:
            meilleurs_classiques[_l["méthode"]] = _l
    tp.tableau([{"méthode": l["méthode"], "meilleur réglage": str(l["réglage"]), "AP validation": l["AP validation"]}
                for l in meilleurs_classiques.values()], mo)
    return construire_classique, meilleurs_classiques


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Les autoencodeurs (deep learning)

    Deux autoencodeurs, entraînés à reconstruire les fenêtres normales d'entraînement ; le score est l'erreur de
    reconstruction (TODO 7 du TD 3, recopié) :

    - **convolutif** : l'architecture du TD 3 (deux convolutions 1D de pas 2, un code de 8 canaux, deux
      convolutions transposées) ;
    - **LSTM** : un LSTM lit la fenêtre et la résume dans son état final (32 nombres) ; un second LSTM la
      reconstruit à partir de ce résumé, recopié à chaque pas (piste « pour aller plus loin » du TD 3).

    Grille : $T \in \{16, 32, 64\}$, 30 époques, graine 0. Les poids sont enregistrés dans `resultats_brique3/` :
    le notebook les recharge au lieu de réentraîner (supprimez-les pour tout refaire, environ 10 minutes sur CPU).
    """)
    return


@app.cell
def _(nn, np, torch):
    class AutoencodeurConv(nn.Module):
        """Autoencodeur convolutif du TD 3 : (lot, T, canaux) -> (lot, T, canaux), T multiple de 4."""

        def __init__(self, canaux):
            super().__init__()
            self.encodeur = nn.Sequential(
                nn.Conv1d(canaux, 16, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv1d(32, 8, 3, padding=1))
            self.decodeur = nn.Sequential(
                nn.ConvTranspose1d(8, 32, 4, stride=2, padding=1), nn.ReLU(),
                nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
                nn.Conv1d(16, canaux, 3, padding=1))

        def forward(self, x):
            return self.decodeur(self.encodeur(x.transpose(1, 2))).transpose(1, 2)

    class AutoencodeurLSTM(nn.Module):
        """Encodeur LSTM -> état final (code) -> décodeur LSTM qui reçoit le code à chaque pas."""

        def __init__(self, canaux, code=32):
            super().__init__()
            self.encodeur = nn.LSTM(canaux, code, batch_first=True)
            self.decodeur = nn.LSTM(code, code, batch_first=True)
            self.sortie = nn.Linear(code, canaux)

        def forward(self, x):
            _, (h, _) = self.encodeur(x)                       # h : (1, lot, code)
            repete = h[-1][:, None, :].repeat(1, x.shape[1], 1)  # le code recopié à chaque pas de temps
            y, _ = self.decodeur(repete)
            return self.sortie(y)

    def erreur_reconstruction(modele, X, lot=2048):
        """Erreur quadratique moyenne par fenêtre (TODO 7 du TD 3), calculée par lots et sans gradient."""
        modele.eval()
        sorties = []
        with torch.no_grad():
            for i in range(0, len(X), lot):
                x = torch.as_tensor(np.asarray(X[i:i + lot]), dtype=torch.float32)
                sorties.append(((modele(x) - x) ** 2).mean(dim=(1, 2)).numpy())
        return np.concatenate(sorties)
    return AutoencodeurConv, AutoencodeurLSTM, erreur_reconstruction


@app.cell
def _(
    AutoencodeurConv,
    AutoencodeurLSTM,
    CAPTEURS,
    DOSSIER_RES,
    ap_global,
    erreur_reconstruction,
    experiences,
    fenetres_normales_train,
    json,
    mo,
    scores_par_seconde,
    torch,
    tp,
):
    ARCHITECTURES = {"autoencodeur convolutif": AutoencodeurConv, "autoencodeur LSTM": AutoencodeurLSTM}

    def charger_ou_entrainer(nom, T):
        """Recharge les poids sauvegardés, ou entraîne l'autoencodeur (30 époques, graine 0) et les sauvegarde."""
        chemin = DOSSIER_RES / f"ae_{'conv' if 'conv' in nom else 'lstm'}_T{T}.pt"
        tp.fixer_graine(0)
        modele = ARCHITECTURES[nom](len(CAPTEURS))
        if chemin.exists():
            sauvegarde = torch.load(chemin, map_location="cpu")
            modele.load_state_dict(sauvegarde["etat"])
            return modele.eval(), sauvegarde["duree"]
        with tp.Chrono() as c:
            modele, _ = tp.entrainer_autoencodeur(modele, fenetres_normales_train(experiences["train"], T), epoques=30)
        modele = modele.cpu().eval()
        torch.save({"etat": modele.state_dict(), "duree": c.secondes}, chemin)
        return modele, c.secondes

    _fichier = DOSSIER_RES / "autoencodeurs_validation.json"
    autoencodeurs = {}
    _resultats = []
    for _nom in mo.status.progress_bar(list(ARCHITECTURES), title="Autoencodeurs"):
        for _T in (16, 32, 64):
            _m, _duree = charger_ou_entrainer(_nom, _T)
            autoencodeurs[(_nom, _T)] = _m
            _sc = [scores_par_seconde(lambda X, m=_m: erreur_reconstruction(m, X), e, _T) for e in experiences["val"]]
            _resultats.append({"méthode": _nom, "réglage": {"T": _T}, "AP validation": round(ap_global(_sc, experiences["val"]), 4),
                               "entraînement (s)": round(_duree), "paramètres": tp.nombre_parametres(_m)})
    _fichier.write_text(json.dumps(_resultats, ensure_ascii=False, indent=1), encoding="utf-8")
    meilleurs_ae = {}
    for _l in _resultats:
        if _l["méthode"] not in meilleurs_ae or _l["AP validation"] > meilleurs_ae[_l["méthode"]]["AP validation"]:
            meilleurs_ae[_l["méthode"]] = _l
    tp.tableau([{**l, "réglage": str(l["réglage"])} for l in _resultats], mo)
    return autoencodeurs, meilleurs_ae


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Choisir le détecteur, le seuil et la persistance (validation)

    Pour chaque famille, on garde le réglage de meilleure AP de validation. Puis, pour chaque détecteur retenu,
    on cherche sur la validation le couple (seuil, persistance $k$) de coût minimal : seuils pris parmi 200
    quantiles des scores de validation, $k \in \{1, 5, 10, 20\}$ secondes. En cas d'égalité de coût, on garde le
    délai médian le plus court.
    """)
    return


@app.cell
def _(
    DOSSIER_RES,
    autoencodeurs,
    bilan_evenements,
    construire_classique,
    erreur_reconstruction,
    experiences,
    fenetres_normales_train,
    json,
    meilleurs_ae,
    meilleurs_classiques,
    mo,
    np,
    scores_par_seconde,
    tp,
):
    def detecteur(ligne):
        """Fonction de score (fenêtres -> scores) et longueur T d'une ligne de résultat retenue."""
        T = ligne["réglage"]["T"]
        if ligne["méthode"].startswith("autoencodeur"):
            m = autoencodeurs[(ligne["méthode"], T)]
            return (lambda X: erreur_reconstruction(m, X)), T
        return construire_classique(ligne["méthode"], ligne["réglage"], fenetres_normales_train(experiences["train"], T)), T

    retenus = {**meilleurs_classiques, **meilleurs_ae}
    detecteurs = {nom: detecteur(l) for nom, l in retenus.items()}
    scores_val = {nom: [scores_par_seconde(f, e, T) for e in experiences["val"]] for nom, (f, T) in detecteurs.items()}

    reglages_seuil = {}
    for _nom, _sc in scores_val.items():
        _tous = np.concatenate(_sc)
        _candidats = []
        for _s in np.quantile(_tous, np.linspace(0.3, 0.999, 200)):
            for _k in (1, 5, 10, 20):
                _b = bilan_evenements(_sc, experiences["val"], _s, _k)
                _candidats.append((_b["coût"], _b["délai médian (s)"] if _b["détectés"] else 1e9, float(_s), _k, _b))
        _cout, _, _seuil, _k, _b = min(_candidats, key=lambda c: (c[0], c[1]))
        reglages_seuil[_nom] = {"seuil": _seuil, "k": _k, **_b}
    (DOSSIER_RES / "seuils_validation.json").write_text(json.dumps(
        {n: {"réglage": retenus[n]["réglage"], "AP validation": retenus[n]["AP validation"], **r} for n, r in reglages_seuil.items()},
        ensure_ascii=False, indent=1), encoding="utf-8")
    tp.tableau([{"détecteur": n, "réglage": str(retenus[n]["réglage"]), "AP validation": retenus[n]["AP validation"],
                 "seuil": round(r["seuil"], 4), "persistance k (s)": r["k"],
                 **{c: r[c] for c in ("détectés", "oubliés", "délai médian (s)", "fausses alertes", "fausses alertes / h", "coût")}}
                for n, r in reglages_seuil.items()], mo)
    return detecteurs, reglages_seuil, retenus, scores_val


@app.cell
def _(experiences, mo, plt, reglages_seuil, retenus, scores_val):
    # Choix final, sur la validation : le meilleur détecteur classique et le meilleur autoencodeur (coût, puis AP).
    _cle = lambda n: (reglages_seuil[n]["coût"], -retenus[n]["AP validation"])
    choix_classique = min([n for n in retenus if not n.startswith("autoencodeur")], key=_cle)
    choix_dl = min([n for n in retenus if n.startswith("autoencodeur")], key=_cle)
    _fig, _axes = plt.subplots(len(experiences["val"]), 1, figsize=(9, 1.25 * len(experiences["val"])), sharex=True)
    for _ax, _e, _i in zip(_axes, experiences["val"], range(len(experiences["val"]))):
        _s = scores_val[choix_dl][_i]
        _ax.plot(_s, lw=0.7)
        _ax.axhline(reglages_seuil[choix_dl]["seuil"], color="k", ls="--", lw=0.7)
        _ax.fill_between(range(len(_s)), 0, _s.max(), where=_e["anomalie"] > 0, color="tab:red", alpha=0.15)
        _ax.axvline(400, color="gray", lw=0.6)
        _ax.set_yscale("log")
        _ax.set_ylabel(_e["nom"], fontsize=7, rotation=0, ha="right")
        _ax.tick_params(labelsize=6)
    _axes[-1].set_xlabel("secondes (trait gris : fin de la calibration ; rouge : anomalie ; pointillés : seuil)")
    _fig.tight_layout()
    mo.vstack([mo.md(f"Retenus sur la validation : **{choix_classique}** (référence classique) et **{choix_dl}** "
                     f"(deep learning). Ci-dessous, le score de **{choix_dl}** sur chaque expérience de validation."), _fig])
    return choix_classique, choix_dl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Quel capteur signale l'anomalie ? (validation)

    Pour le technicien, savoir *quel* capteur s'écarte est aussi utile que l'alerte. Pour l'autoencodeur retenu,
    on décompose l'erreur de reconstruction capteur par capteur, en moyenne sur les secondes anormales des
    expériences de validation, rapportée à la même erreur pendant le fonctionnement normal.
    """)
    return


@app.cell
def _(
    CALIBRATION,
    CAPTEURS,
    DOSSIER_RES,
    autoencodeurs,
    calibrer,
    choix_dl,
    experiences,
    fenetres_finissant_en,
    json,
    mo,
    np,
    retenus,
    torch,
    tp,
):
    def erreur_par_capteur(modele, experience, T):
        """Erreur de reconstruction du dernier instant de chaque fenêtre, capteur par capteur : (secondes, capteurs)."""
        x = torch.as_tensor(fenetres_finissant_en(calibrer(experience["valeurs"]).astype(np.float32), T))
        with torch.no_grad():
            e = ((modele(x) - x) ** 2)[:, -1, :].numpy()
        return np.r_[np.repeat(e[:1], T - 1, axis=0), e]

    _T = retenus[choix_dl]["réglage"]["T"]
    _m = autoencodeurs[(choix_dl, _T)]
    _anorm, _norm = [], []
    for _e in experiences["val"]:
        _err = erreur_par_capteur(_m, _e, _T)[CALIBRATION:]
        _y = _e["anomalie"][CALIBRATION:].astype(bool)
        _anorm.append(_err[_y])
        _norm.append(_err[~_y])
    _ratio = np.concatenate(_anorm).mean(0) / np.concatenate(_norm).mean(0)
    _ordre = np.argsort(-_ratio)
    (DOSSIER_RES / "capteurs_validation.json").write_text(json.dumps(
        {CAPTEURS[i]: round(float(_ratio[i]), 2) for i in _ordre}, ensure_ascii=False, indent=1), encoding="utf-8")
    tp.tableau([{"capteur": CAPTEURS[i], "erreur pendant l'anomalie / erreur normale": round(float(_ratio[i]), 1)} for i in _ordre], mo)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Mesure finale sur les expériences de test (une seule fois)

    Tous les choix sont figés : détecteurs, réglages, seuils et persistances viennent de la validation. On les
    applique tels quels aux expériences de test, jamais vues jusqu'ici.
    """)
    return


@app.cell
def _(
    DOSSIER_RES,
    ap_global,
    bilan_evenements,
    choix_classique,
    choix_dl,
    detecteurs,
    experiences,
    json,
    mo,
    reglages_seuil,
    scores_par_seconde,
    tp,
):
    resultats_test = []
    for _nom in (choix_classique, choix_dl):
        _f, _T = detecteurs[_nom]
        _sc = [scores_par_seconde(_f, e, _T) for e in experiences["test"]]
        _b = bilan_evenements(_sc, experiences["test"], reglages_seuil[_nom]["seuil"], reglages_seuil[_nom]["k"])
        _par_exp = [bilan_evenements([s], [e], reglages_seuil[_nom]["seuil"], reglages_seuil[_nom]["k"]) for s, e in zip(_sc, experiences["test"])]
        resultats_test.append({"détecteur": _nom, "AP test": round(ap_global(_sc, experiences["test"]), 3), **_b,
                               "oubliés (noms)": ", ".join(e["nom"] for e, b in zip(experiences["test"], _par_exp) if b["oubliés"])})
    (DOSSIER_RES / "resultats_test.json").write_text(json.dumps(resultats_test, ensure_ascii=False, indent=1), encoding="utf-8")
    mo.vstack([mo.md(f"**{len(experiences['test'])} expériences de test**, une anomalie chacune."), tp.tableau(resultats_test, mo)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Analyse

    **Réglage (validation, 9 expériences).** Les détecteurs sont proches en AP : Isolation Forest 0,878
    ($T = 16$, 300 arbres), autoencodeur LSTM 0,877 ($T = 32$), autoencodeur convolutif 0,874 ($T = 64$), écart
    maximal 0,871 ($T = 16$), ACP nettement derrière (0,729). L'AP ne départage donc pas le deep learning et les
    références. C'est le **coût** qui les sépare, et pas dans le sens attendu : sur la validation, l'écart maximal
    (k = 10 s) détecte les 9 anomalies avec 29 épisodes de fausse alerte (coût 29), alors que l'autoencodeur LSTM
    (k = 5 s) n'a que 6 fausses alertes mais **oublie `other/1`** (coût 56). C'est l'expérience dont l'anomalie
    commence à 104 s, pendant la calibration : l'autoencodeur compare la pompe à un démarrage déjà anormal et ne
    voit plus rien d'étrange. L'écart maximal la détecte quand même (52 s de délai), parce que l'anomalie continue de
    s'aggraver.

    **Choix (validation).** Selon la règle fixée à la section 5, la référence retenue est l'**écart maximal** et le
    deep learning retenu est l'**autoencodeur LSTM**. Sur la validation, c'est la référence qui coûte le moins.

    **Test (8 expériences, mesuré une fois).** Les deux détectent les **8 anomalies sur 8**. L'écart maximal lève
    **23 épisodes de fausse alerte** (31,9 par heure de fonctionnement normal) pour un délai médian de 0 s ;
    l'autoencodeur LSTM n'en lève que **4** (5,5 par heure), mais avec un délai médian de **61,5 s**. Avec notre
    hypothèse (un oubli vaut 50 fausses alertes), coût de test 23 contre 4. Le test donne l'avantage à
    l'autoencodeur, la validation à la référence : avec 8 et 9 événements, **aucune des deux mesures n'est
    concluante**. Un seul oubli suffit à renverser le classement.

    **Ce qui compte pour l'usine.** Les deux approches ne font pas les mêmes erreurs. La référence alerte tout de
    suite mais dérange le technicien environ 30 fois par heure de fonctionnement normal : c'est inexploitable tel
    quel, quel que soit le coût unitaire choisi. L'autoencodeur dérange 5 à 8 fois par heure et alerte environ une
    minute après le début de l'anomalie ; il ne voit rien si la pompe est déjà anormale à sa mise en service.

    **Capteurs.** Pendant les anomalies, l'erreur de reconstruction de l'autoencodeur est 530 fois (accéléromètre 2)
    et 427 fois (accéléromètre 1) plus forte qu'en fonctionnement normal, contre 7 fois pour le thermocouple et
    environ 1 pour les autres capteurs. Ce sont les **vibrations** qui trahissent l'anomalie : c'est l'information
    à donner au technicien avec l'alerte.

    **Limites.** Un banc d'essai, des anomalies provoquées, une par expérience, 17 expériences en validation et en
    test : les taux de fausses alertes sont mesurés sur environ 2 heures de fonctionnement normal en tout. La
    calibration suppose les 400 premières secondes saines. Nos coûts (10 000 € et 200 €) sont des hypothèses.

    ## 9. Fiche de décision (volet maintenance)

    | Rubrique | Réponse |
    |---|---|
    | Problème métier | Alerter avant la panne d'une pompe, à partir de 8 capteurs à 1 Hz |
    | Référence classique et son score | Écart maximal à la calibration ($T$ = 16 s, persistance 10 s) : AP test 0,856, 8/8 anomalies, 23 fausses alertes (31,9 / h), délai médian 0 s |
    | Modèle retenu et pourquoi | Autoencodeur LSTM ($T$ = 32 s, persistance 5 s, 14 088 paramètres) : 6 fois moins de fausses alertes au test ; mais il a manqué une anomalie en validation |
    | Métrique principale et score | Coût $50 \times$ oublis $+$ fausses alertes : test 4 (autoencodeur) contre 23 (référence) ; validation 56 contre 29 |
    | Seuil retenu, justification | Seuil et persistance de coût minimal sur la validation, avec un oubli à 10 000 € et une fausse alerte à 200 € |
    | Coût (entraînement, inférence, matériel) | 12 s d'entraînement sur CPU ; inférence négligeable (une fenêtre par seconde) |
    | Principaux cas d'échec | Pompe déjà anormale pendant la calibration (oubli de `other/1`) ; délai d'environ une minute |
    | Le deep learning est-il justifié ici ? | Pas démontré : AP équivalentes, classement des coûts inversé entre validation et test, sur trop peu d'événements |
    | Déployable en l'état ? | Non : il faut un essai sur les vraies pompes de l'usine (plusieurs semaines, avec les maintenances réelles comme vérité), une calibration vérifiée par un technicien, et les deux détecteurs en parallèle pour les départager |
    """)
    return


if __name__ == "__main__":
    app.run()
