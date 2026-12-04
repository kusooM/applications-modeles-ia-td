"""Partie 3 : maintenance des pompes (SKAB). Détecter les anomalies de fonctionnement assez tôt pour intervenir.

Déroulé :
1. découpage par expérience (jamais au hasard dans le temps) : entraînement, validation, test ;
2. deux définitions du « normal », comparées sur la validation :
   - « entraînement » : moyenne et écart-type de chaque capteur calculés sur les secondes normales des
     expériences d'entraînement, puis appliqués tels quels à toutes les expériences ;
   - « démarrage » : chaque pompe est calibrée sur ses 400 premières secondes, supposées normales, sans regarder
     aucune étiquette (protocole B du TD 3) ; c'est ce que ferait un système installé sur une nouvelle pompe ;
3. références sans deep learning (écart maximal, ACP, Isolation Forest) et autoencodeurs (convolutif, LSTM),
   réglés sur la validation (précision moyenne, AP) ;
4. seuil et persistance de l'alerte tirés de l'hypothèse de coût (validation) ;
5. mesure unique sur les expériences de test, puis analyse expérience par expérience.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

import commun as c
from commun import tp

CALIBRATION = 400  # secondes : début de chaque expérience, jamais évalué (calibration du protocole « démarrage »)
PROTOCOLES = ("entraînement", "démarrage")


# ----------------------------------------------------------------------------------------------------------------
# Données
# ----------------------------------------------------------------------------------------------------------------
def charger_experiences() -> dict:
    """Découpage par expérience : dans chaque groupe (valve1, valve2, other), l'expérience de rang r va en test si
    r % 4 == 3, en validation si r % 4 == 1, sinon en entraînement (environ 50/25/25, les trois groupes partout)."""
    skab = tp.charger_skab()
    exps = {"train": [], "val": [], "test": []}
    for groupe in ("valve1", "valve2", "other"):
        for r, df in enumerate(skab[groupe]):
            partie = "test" if r % 4 == 3 else "val" if r % 4 == 1 else "train"
            exps[partie].append({"nom": f"{groupe}/{r}", "valeurs": df[tp.SKAB_CAPTEURS].to_numpy(np.float32),
                                 "anomalie": df["anomaly"].to_numpy().astype(int)})
    return exps


class Normalisation:
    """Centre et réduit chaque capteur. Les statistiques ne viennent jamais des expériences évaluées, sauf le
    démarrage (non étiqueté, non évalué) de chaque pompe dans le protocole « démarrage »."""

    def __init__(self, protocole: str, exps_train):
        self.protocole = protocole
        if protocole == "entraînement":
            normal = np.concatenate([e["valeurs"][e["anomalie"] == 0] for e in exps_train])
            self.moyenne, self.ecart = normal.mean(0), normal.std(0) + 1e-6

    def __call__(self, valeurs):
        if self.protocole == "démarrage":
            ref = valeurs[:CALIBRATION]
            return (valeurs - ref.mean(0)) / (ref.std(0) + 1e-6)
        return (valeurs - self.moyenne) / self.ecart


def fenetres(serie, T):
    """Toutes les fenêtres de longueur T ; la fenêtre i se termine à l'instant i + T - 1 (détection en ligne)."""
    return np.lib.stride_tricks.sliding_window_view(serie, T, axis=0).transpose(0, 2, 1).astype(np.float32)


def fenetres_normales_train(norm, exps_train, T, pas=2):
    """Fenêtres d'entraînement sans aucune seconde anormale (les étiquettes d'entraînement peuvent servir à ce tri)."""
    sortie = []
    for e in exps_train:
        x = norm(e["valeurs"])
        for i in range(0, len(x) - T + 1, pas):
            if e["anomalie"][i:i + T].sum() == 0:
                sortie.append(x[i:i + T])
    return np.stack(sortie).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------
# Mesures : AP par seconde pour régler, puis comptes par événement pour le seuil
# ----------------------------------------------------------------------------------------------------------------
def evaluees(n):
    """Secondes évaluées : après les CALIBRATION premières, dans les deux protocoles (mêmes secondes comparées)."""
    m = np.zeros(n, bool)
    m[CALIBRATION:] = True
    return m


def ap_global(scores, exps):
    s = np.concatenate([sc[evaluees(len(sc))] for sc in scores])
    y = np.concatenate([e["anomalie"][evaluees(len(e["anomalie"]))] for e in exps])
    return float(average_precision_score(y, s))


def alertes(score, seuil, k):
    """Alerte à l'instant t si le score dépasse le seuil pendant les k dernières secondes (persistance)."""
    cumul = np.convolve((score > seuil).astype(int), np.ones(k, int))[:len(score)]
    return cumul >= k


def episodes(b):
    """(début, fin exclue) des suites de True."""
    d = np.diff(np.r_[0, b.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def bilan_evenements(scores, exps, seuil, k, detail=False):
    """Anomalie détectée si au moins une alerte tombe pendant son déroulement ; fausse alerte = un épisode
    d'alerte pendant un fonctionnement normal. Coût = COUT_OUBLI_POMPE x oublis + fausses alertes."""
    det = oub = fa = s_norm = 0
    delais, lignes = [], []
    for sc, e in zip(scores, exps):
        m = evaluees(len(sc))
        a = alertes(sc, seuil, k) & m
        y = e["anomalie"].astype(bool)
        d_exp, o_exp, delai_exp = 0, 0, None
        for debut, fin in episodes(y & m):
            touche = np.flatnonzero(a[debut:fin])
            if len(touche):
                d_exp += 1
                delais.append(int(touche[0]))
                delai_exp = int(touche[0]) if delai_exp is None else delai_exp
            else:
                o_exp += 1
        fa_exp = len(episodes(a & ~y))
        det, oub, fa, s_norm = det + d_exp, oub + o_exp, fa + fa_exp, s_norm + int((m & ~y).sum())
        if detail:
            duree = int((y & m).sum())
            lignes.append({"expérience": e["nom"], "anomalie (s)": duree, "détectée": bool(d_exp),
                           "délai (s)": delai_exp, "fausses alertes": fa_exp,
                           "fonctionnement normal évalué (min)": round(int((m & ~y).sum()) / 60, 1)})
    sortie = {"détectées": det, "oubliées": oub, "délai médian (s)": float(np.median(delais)) if delais else None,
              "fausses alertes": fa, "fausses alertes / h": round(fa / max(1, s_norm) * 3600, 2),
              "coût": c.COUT_OUBLI_POMPE * oub + fa}
    return (sortie, lignes) if detail else sortie


# ----------------------------------------------------------------------------------------------------------------
# Détecteurs
# ----------------------------------------------------------------------------------------------------------------
class AutoencodeurConv(nn.Module):
    """Autoencodeur convolutif du TD 3 : (lot, T, capteurs) -> (lot, T, capteurs), T multiple de 4."""

    def __init__(self, canaux):
        super().__init__()
        self.encodeur = nn.Sequential(nn.Conv1d(canaux, 16, 5, stride=2, padding=2), nn.ReLU(),
                                      nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(), nn.Conv1d(32, 8, 3, padding=1))
        self.decodeur = nn.Sequential(nn.ConvTranspose1d(8, 32, 4, stride=2, padding=1), nn.ReLU(),
                                      nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
                                      nn.Conv1d(16, canaux, 3, padding=1))

    def forward(self, x):
        return self.decodeur(self.encodeur(x.transpose(1, 2))).transpose(1, 2)


class AutoencodeurLSTM(nn.Module):
    """Un LSTM résume la fenêtre dans son état final (32 nombres) ; un second la reconstruit à partir de ce résumé."""

    def __init__(self, canaux, code=32):
        super().__init__()
        self.encodeur = nn.LSTM(canaux, code, batch_first=True)
        self.decodeur = nn.LSTM(code, code, batch_first=True)
        self.sortie = nn.Linear(code, canaux)

    def forward(self, x):
        _, (h, _) = self.encodeur(x)
        y, _ = self.decodeur(h[-1][:, None, :].repeat(1, x.shape[1], 1))
        return self.sortie(y)


def erreur_reconstruction(modele, X, lot=2048):
    """Erreur quadratique moyenne de reconstruction par fenêtre : le score d'anomalie des autoencodeurs."""
    modele.eval()
    with torch.no_grad():
        return np.concatenate([((modele(torch.as_tensor(X[i:i + lot])) - torch.as_tensor(X[i:i + lot])) ** 2)
                               .mean(dim=(1, 2)).numpy() for i in range(0, len(X), lot)])


def autoencodeur(protocole, arch, T, norm, exps_train):
    """Recharge les poids sauvegardés, ou entraîne l'autoencodeur (30 époques, graine 0, environ 10 s sur CPU)."""
    suffixe = "" if protocole == "démarrage" else "_normtrain"
    chemin = c.SAUVEGARDES / f"skab_ae_{arch}_T{T}{suffixe}.pt"
    tp.fixer_graine(0)
    modele = (AutoencodeurConv if arch == "conv" else AutoencodeurLSTM)(len(tp.SKAB_CAPTEURS))
    if chemin.exists():
        modele.load_state_dict(torch.load(chemin, map_location="cpu")["etat"])
        return modele.eval()
    with tp.Chrono() as ch:
        modele, _ = tp.entrainer_autoencodeur(modele, fenetres_normales_train(norm, exps_train, T), epoques=30)
    modele = modele.cpu().eval()
    torch.save({"etat": modele.state_dict(), "duree": ch.secondes}, chemin)
    return modele


GRILLE = ([("écart maximal", {"T": T}) for T in (16, 32, 64)]
          + [("ACP", {"T": T, "variance": v}) for T in (16, 32, 64) for v in (0.8, 0.9, 0.95, 0.99)]
          + [("Isolation Forest", {"T": T, "arbres": a, "échantillons": m}) for T in (16, 32, 64)
             for a in (100, 300) for m in (256, 1.0)]
          + [(f"autoencodeur {a}", {"T": T}) for a in ("convolutif", "LSTM") for T in (16, 32, 64)])


def construire(nom, reglage, protocole, norm, exps_train):
    """Fonction de score (fenêtres (N, T, capteurs) -> scores (N,)) apprise sur les fenêtres normales d'entraînement."""
    T = reglage["T"]
    if nom == "écart maximal":  # aucun apprentissage : le plus grand écart d'un capteur, en écarts-types
        return lambda X: np.abs(X).max(axis=(1, 2))
    if nom.startswith("autoencodeur"):
        m = autoencodeur(protocole, "conv" if "conv" in nom else "lstm", T, norm, exps_train)
        return lambda X: erreur_reconstruction(m, X)
    plat = fenetres_normales_train(norm, exps_train, T)
    plat = plat.reshape(len(plat), -1)
    if nom == "ACP":
        pca = PCA(reglage["variance"], random_state=0).fit(plat)
        return lambda X: ((X.reshape(len(X), -1) - pca.inverse_transform(pca.transform(X.reshape(len(X), -1)))) ** 2).mean(1)
    foret = IsolationForest(n_estimators=reglage["arbres"], max_samples=reglage["échantillons"], random_state=0).fit(plat)
    return lambda X: -foret.score_samples(X.reshape(len(X), -1))


def scores_par_seconde(f, norm, e, T):
    """Score de chaque seconde : celui de la fenêtre des T dernières secondes (les T - 1 premières reçoivent le
    premier score, elles sont de toute façon dans la calibration, non évaluée)."""
    s = f(fenetres(norm(e["valeurs"]), T))
    return np.r_[np.full(T - 1, s[0]), s]


def regler_seuil(scores_val, exps_val):
    """Seuil (200 quantiles des scores de validation) et persistance k (1, 5, 10 ou 20 s) de coût minimal sur la
    validation ; à coût égal, le délai médian le plus court."""
    tous = np.concatenate(scores_val)
    candidats = []
    for s in np.quantile(tous, np.linspace(0.3, 0.999, 200)):
        for k in (1, 5, 10, 20):
            b = bilan_evenements(scores_val, exps_val, s, k)
            candidats.append((b["coût"], b["délai médian (s)"] if b["détectées"] else 1e9, float(s), k, b))
    cout, _, seuil, k, b = min(candidats, key=lambda x: (x[0], x[1]))
    return {"seuil": seuil, "persistance (s)": k, **b}


def lancer() -> dict:
    c.journal("Partie 3 - SKAB : réglage des détecteurs sur la validation")
    exps = charger_experiences()
    res = {"découpage": {p: [e["nom"] for e in l] for p, l in exps.items()},
           "hypothèse de coût": f"une panne non anticipée = {c.COUT_OUBLI_POMPE} fausses alertes (10 000 euros contre 200 euros)"}
    normes = {p: Normalisation(p, exps["train"]) for p in PROTOCOLES}

    # 1. Grille de réglage (AP de validation), pour les deux protocoles. Sauvegardée : quelques minutes de calcul.
    fichier = c.SAUVEGARDES / "skab_grille_validation.json"
    grille = c.lire_json(fichier) if fichier.exists() else []
    if not grille:
        for p in PROTOCOLES:
            for nom, reglage in GRILLE:
                f = construire(nom, reglage, p, normes[p], exps["train"])
                sc = [scores_par_seconde(f, normes[p], e, reglage["T"]) for e in exps["val"]]
                grille.append({"protocole": p, "méthode": nom, "réglage": reglage, "AP validation": round(ap_global(sc, exps["val"]), 4)})
        fichier.write_text(c.json.dumps(grille, ensure_ascii=False, indent=1), encoding="utf-8")
    meilleurs = {}
    for l in grille:
        cle = (l["protocole"], l["méthode"])
        if cle not in meilleurs or l["AP validation"] > meilleurs[cle]["AP validation"]:
            meilleurs[cle] = l

    # 2. Seuil et persistance de chaque détecteur retenu (validation).
    c.journal("Partie 3 - SKAB : seuils tirés du coût (validation)")
    detecteurs, reglages = {}, []
    for (p, nom), l in meilleurs.items():
        f = construire(nom, l["réglage"], p, normes[p], exps["train"])
        detecteurs[(p, nom)] = (f, l["réglage"]["T"])
        sc = [scores_par_seconde(f, normes[p], e, l["réglage"]["T"]) for e in exps["val"]]
        reglages.append({"protocole": p, "méthode": nom, "réglage": l["réglage"], "AP validation": l["AP validation"],
                         "deep learning": nom.startswith("autoencodeur"), **regler_seuil(sc, exps["val"])})
    res["validation"] = reglages

    # 3. Choix sur la validation : la meilleure référence sans deep learning et le meilleur autoencodeur
    # (coût de validation, puis AP), tous protocoles confondus.
    cle = lambda r: (r["coût"], -r["AP validation"])
    choix = {"référence": min([r for r in reglages if not r["deep learning"]], key=cle),
             "deep learning": min([r for r in reglages if r["deep learning"]], key=cle)}

    # 4. Mesure unique sur le test.
    c.journal("Partie 3 - SKAB : mesure finale sur le test")
    res["test"] = {}
    scores_test = {}
    for role, r in choix.items():
        f, T = detecteurs[(r["protocole"], r["méthode"])]
        sc = [scores_par_seconde(f, normes[r["protocole"]], e, T) for e in exps["test"]]
        scores_test[role] = sc
        b, lignes = bilan_evenements(sc, exps["test"], r["seuil"], r["persistance (s)"], detail=True)
        res["test"][role] = {"détecteur": f"{r['méthode']} (normal : {r['protocole']})", "réglage": r["réglage"],
                             "seuil": r["seuil"], "persistance (s)": r["persistance (s)"],
                             "AP test": round(ap_global(sc, exps["test"]), 3), **b, "par expérience": lignes}

    # 5. Quel capteur signale l'anomalie ? (pour l'autoencodeur retenu, validation)
    r = choix["deep learning"]
    m = autoencodeur(r["protocole"], "conv" if "conv" in r["méthode"] else "lstm", r["réglage"]["T"],
                     normes[r["protocole"]], exps["train"])
    anorm, norm_ = [], []
    for e in exps["val"]:
        x = torch.as_tensor(fenetres(normes[r["protocole"]](e["valeurs"]), r["réglage"]["T"]))
        with torch.no_grad():
            err = ((m(x) - x) ** 2)[:, -1, :].numpy()
        y = e["anomalie"][r["réglage"]["T"] - 1:].astype(bool)
        garder = np.arange(len(y)) + r["réglage"]["T"] - 1 >= CALIBRATION
        anorm.append(err[y & garder])
        norm_.append(err[~y & garder])
    rapport = np.concatenate(anorm).mean(0) / np.concatenate(norm_).mean(0)
    res["capteurs (validation) : erreur pendant l'anomalie / erreur normale"] = {
        tp.SKAB_CAPTEURS[i]: round(float(rapport[i]), 1) for i in np.argsort(-rapport)}
    c.ecrire_json("maintenance.json", res)
    return {"res": res, "scores_test": scores_test, "exps_test": exps["test"]}
