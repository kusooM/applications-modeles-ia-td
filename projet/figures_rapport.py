"""Figures du rapport, produites à partir des résultats sauvegardés par les briques 3 et 4.

À lancer depuis la racine du dépôt, après les notebooks : uv run python projet/figures_rapport.py
Les images sont écrites dans projet/rapport_figures/.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJET = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJET.parent / "outils"))
import tp_utils as tp  # noqa: E402

SORTIE = PROJET / "rapport_figures"
SORTIE.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def lire(chemin):
    return json.loads((PROJET / chemin).read_text(encoding="utf-8"))


# Figure 1 : le système et la référence sur le test (brique 4, section 7).
test = lire("resultats_brique4/resultats_test.json")["systèmes"]
noms = ["Référence\nsans deep learning", "YOLOv8n 320 px\n(non optimisé)", "Système retenu\nYOLOv8n 224 px"]
fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.6))
for ax, (cle, titre) in zip(axes, [("rappel", "Défauts trouvés (rappel)"), ("type image (accuracy)", "Type de l'image juste"),
                                   ("coût", "Coût : 10 x oublis + fausses alertes")]):
    v = [s[cle] for s in test]
    barres = ax.bar(range(3), v, color=["#9aa5b1", "#7fb3d5", "#1f6fb2"])
    ax.set_xticks(range(3), noms, fontsize=7)
    ax.set_title(titre, fontsize=9)
    for b, x in zip(barres, v):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{x:.0%}" if x <= 1 else f"{x:,}".replace(",", " "),
                ha="center", va="bottom", fontsize=8)
    if cle != "coût":
        ax.set_ylim(0, 1.1)
        ax.set_yticks([])
    else:
        ax.set_yticks([])
fig.tight_layout()
fig.savefig(SORTIE / "fig1_test.png", dpi=200)
plt.close(fig)

# Figure 2 : rappel par type sur le test (brique 4, section 8).
par_type = lire("resultats_brique4/test_par_type.json")
fig, ax = plt.subplots(figsize=(8.6, 2.3))
r = [float(l["rappel"].rstrip("%")) / 100 for l in par_type]
barres = ax.bar([l["type"] for l in par_type], r, color=["#c0392b" if x < 0.8 else "#1f6fb2" for x in r])
for b, x in zip(barres, r):
    ax.text(b.get_x() + b.get_width() / 2, x, f"{x:.0%}", ha="center", va="bottom", fontsize=8)
ax.set_ylim(0, 1.1)
ax.set_yticks([])
ax.set_title("Part des défauts trouvés, par type (test, système retenu)", fontsize=9)
fig.tight_layout()
fig.savefig(SORTIE / "fig2_par_type.png", dpi=200)
plt.close(fig)

# Figure 3 : robustesse (brique 4, section 5, validation).
rob = lire("resultats_brique4/robustesse_validation.json")
fig, ax = plt.subplots(figsize=(8.6, 2.4))
x = np.arange(len(rob))
ax.bar(x - 0.2, [l["rappel"] for l in rob], 0.4, label="défauts trouvés (rappel)", color="#1f6fb2")
ax.bar(x + 0.2, [l["type image (accuracy)"] for l in rob], 0.4, label="type de l'image juste", color="#7fb3d5")
ax.set_xticks(x, [l["dégradation"] for l in rob])
ax.set_ylim(0, 1.15)
ax.set_yticks([0, 0.5, 1], ["0 %", "50 %", "100 %"])
ax.legend(fontsize=8, ncol=2, loc="upper right", frameon=False)
ax.set_title("Robustesse à des images dégradées (validation)", fontsize=9)
fig.tight_layout()
fig.savefig(SORTIE / "fig3_robustesse.png", dpi=200)
plt.close(fig)

# Figure 4 : exemples de détections sur le test, une image par type (système retenu, 224 px, seuil 0,10).
dossier = tp.DONNEES / "neu-yolo-commun"
images = tp.lister_images(dossier, "test")
modele = tp.charger_yolo(str(PROJET / "resultats_brique2" / "yolo_neu_20ep.pt"))
choisies = []
for c in range(6):
    choisies.append(next(p for p in images if (tp.lire_annotations(p)[1] == c).all() and len(tp.lire_annotations(p)[1]) >= 1
                         and p not in choisies))
vignettes = []
for p in choisies:
    vb, _ = tp.lire_annotations(p)
    r = modele.predict(str(p), imgsz=224, conf=0.10, agnostic_nms=True, verbose=False)[0].boxes
    im = tp.dessiner_boites(tp.Image.open(p).convert("RGB"), vb, classes=[1] * len(vb), epaisseur=2)
    im = tp.dessiner_boites(im, r.xyxy.numpy(), classes=[0] * len(r), epaisseur=2)
    vignettes.append(im)
fig, axes = plt.subplots(1, 6, figsize=(8.6, 1.9))
for ax, im, p in zip(axes, vignettes, choisies):
    ax.imshow(im)
    ax.set_title(p.stem.rsplit("_", 1)[0], fontsize=7)
    ax.axis("off")
fig.tight_layout()
fig.savefig(SORTIE / "fig4_exemples.png", dpi=200)
plt.close(fig)
print("Figures écrites dans", SORTIE)
