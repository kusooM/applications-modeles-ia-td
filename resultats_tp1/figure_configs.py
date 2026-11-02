"""Trace l'accuracy de validation par époque de chaque configuration (lit configs_finetuning_validation.json)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on enregistre seulement l'image
import matplotlib.pyplot as plt  # noqa: E402

ici = Path(__file__).resolve().parent
res = json.loads((ici / "configs_finetuning_validation.json").read_text(encoding="utf-8"))
fig, ax = plt.subplots(figsize=(7, 4))
for r in res:
    acc = r["accuracy validation par époque"]
    ax.plot(range(1, len(acc) + 1), acc, marker="o",
            label=f"{r['étages dégelés']} étage(s), LR backbone {r['lr backbone']} ({r['durée (s)']} s)")
ax.set_xlabel("époque")
ax.set_ylabel("accuracy de validation (370 images)")
ax.set_title("EfficientNet-B0, 160 px : configurations comparées sur la validation", fontsize=10)
ax.grid(alpha=0.3)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(ici / "figures" / "etape6_configurations_validation.png", dpi=110)
