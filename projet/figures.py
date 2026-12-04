"""Figures du rapport, produites à partir des résultats du pipeline (projet/resultats/figures/)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import commun as c  # noqa: E402

# Palette (deux premières couleurs d'une palette validée pour les daltoniens), texte en gris foncé.
BLEU, ORANGE, GRIS, TEXTE = "#257de0", "#f47230", "#9a9a9a", "#333333"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXTE, "xtick.color": TEXTE,
                     "ytick.color": TEXTE, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight"})


def _barres_groupees(ax, etiquettes, series, couleurs, format_valeur="{:.0%}"):
    """Barres groupées, fines, avec un espace entre les barres et la valeur écrite au-dessus."""
    n = len(series)
    largeur = 0.8 / n
    x = np.arange(len(etiquettes))
    for i, ((nom, valeurs), coul) in enumerate(zip(series.items(), couleurs)):
        pos = x - 0.4 + largeur * (i + 0.5)
        ax.bar(pos, valeurs, largeur * 0.9, color=coul, label=nom)
        for xx, v in zip(pos, valeurs):
            ax.text(xx, v + 0.01, format_valeur.format(v), ha="center", va="bottom", fontsize=7, color=TEXTE)
    ax.set_xticks(x, etiquettes)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.16), ncol=n)


def inspection(p1: dict) -> None:
    res = p1["res"]
    # Figure 1 : rappel type par type sur le test, système retenu contre référence.
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    noms = [l["type"].replace("_", "\n") for l in res["test par type"]]
    _barres_groupees(ax, noms, {"Référence sans deep learning": [l["référence"]["rappel"] for l in res["test par type"]],
                                "Système retenu (YOLOv8n)": [l["système retenu"]["rappel"] for l in res["test par type"]]},
                     [GRIS, BLEU])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("défauts trouvés (rappel)")
    fig.savefig(c.FIGURES / "fig1_rappel_par_type_test.png")
    plt.close(fig)

    # Figure 2 : exemples de test, une image par type (vert : annotation, rouge : système).
    images, verites, y_img = p1["images"]["test"], p1["verites"]["test"], p1["y_img"]["test"]
    fig, axes = plt.subplots(1, 6, figsize=(10, 2.0))
    for k, ax in enumerate(axes):
        i = int(np.flatnonzero(y_img == k)[0])
        im = c.tp.dessiner_boites(Image.open(images[i]).convert("RGB"), verites[i][0], classes=[1] * len(verites[i][0]))
        im = c.tp.dessiner_boites(im, [p[0] for p in p1["preds_test"][i]], classes=[0] * len(p1["preds_test"][i]), epaisseur=2)
        ax.imshow(im)
        ax.set_title(c.NEU_CLASSES[k].replace("_", " "), fontsize=8)
        ax.axis("off")
    fig.savefig(c.FIGURES / "fig2_exemples_test.png")
    plt.close(fig)

    # Figure 3 : robustesse (validation).
    rob = res["robustesse (validation)"]
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    _barres_groupees(ax, [r["dégradation"] for r in rob], {"défauts trouvés": [r["rappel"] for r in rob],
                                                           "type de l'image juste": [r["type image juste"] for r in rob]},
                     [BLEU, ORANGE])
    ax.set_ylim(0, 1.12)
    fig.savefig(c.FIGURES / "fig3_robustesse_validation.png")
    plt.close(fig)


def defauts_rares() -> None:
    r = c.lire_json(c.RESULTATS / "defauts_rares.json")
    noms = list(r["test"])
    courts = [n.split(".")[0] for n in noms]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    _barres_groupees(ax, courts, {f"validation ({r['validation : défauts rares']} inclusions)": [r["validation"][n]["rare : rappel typé"] for n in noms],
                                  f"test ({r['test : défauts rares']} inclusions)": [r["test"][n]["rare : rappel typé"] for n in noms]},
                     [GRIS, BLEU])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("inclusions trouvées\net bien nommées")
    fig.savefig(c.FIGURES / "fig4_defauts_rares.png")
    plt.close(fig)


def maintenance(m: dict) -> None:
    """Score de l'autoencodeur retenu au cours du temps, sur quatre expériences de test."""
    r = m["res"]["test"]["deep learning"]
    exps, scores = m["exps_test"], m["scores_test"]["deep learning"]
    # Une expérience de chaque groupe (valve1, valve2, other) et une deuxième de valve1.
    choisies = [i for i, e in enumerate(exps) if e["nom"] in ("valve1/3", "valve1/15", "valve2/3", "other/11")]
    fig, axes = plt.subplots(len(choisies), 1, figsize=(7.2, 1.3 * len(choisies)), sharex=False)
    for ax, i in zip(np.atleast_1d(axes), choisies):
        s, e = scores[i], exps[i]
        ax.fill_between(np.arange(len(s)), 0, 1, where=e["anomalie"] > 0, color=ORANGE, alpha=0.18,
                        transform=ax.get_xaxis_transform(), label="anomalie (étiquette)")
        ax.plot(s, color=BLEU, lw=1.2, label="score de l'autoencodeur")
        ax.axhline(r["seuil"], color=TEXTE, lw=0.8, ls="--", label="seuil d'alerte")
        ax.axvline(400, color=GRIS, lw=0.8)
        ax.set_yscale("log")
        ax.set_ylabel(e["nom"], rotation=0, ha="right", va="center")
        ax.tick_params(labelsize=7)
    np.atleast_1d(axes)[0].legend(loc="upper left", bbox_to_anchor=(0, 1.5), ncol=3, fontsize=7)
    np.atleast_1d(axes)[-1].set_xlabel("secondes (trait gris : fin des 400 s de démarrage, non évaluées)")
    fig.savefig(c.FIGURES / "fig5_pompes_test.png")
    plt.close(fig)
