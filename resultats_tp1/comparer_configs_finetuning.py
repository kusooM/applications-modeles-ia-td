"""TD 1, étape 6 : comparaison de plusieurs configurations de fine-tuning sur la VALIDATION.

Le notebook ne conserve que le dernier entraînement lancé. Ce script rejoue, pour chaque configuration, exactement
la cellule « Lancer le fine-tuning » de tp1_vision.py (mêmes fonctions geler_backbone / entrainer_une_epoque
importées du notebook, même graine, mêmes transformations, même perte) et enregistre l'accuracy de validation
à chaque époque. Le jeu de test n'est jamais chargé ici.

Usage, depuis la racine du dépôt :
    uv run python resultats_tp1/comparer_configs_finetuning.py
Résultat : resultats_tp1/configs_finetuning_validation.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "outils"))
sys.path.insert(0, str(RACINE))
import tp_utils as tp  # noqa: E402
from tp1_vision import entrainer_une_epoque, geler_backbone  # noqa: E402  (fonctions @app.function du notebook)


def creer_optimiseur(modele, lr_tete, lr_backbone):
    """Copie conforme du TODO 4 du notebook (cellule marimo, donc non importable)."""
    params_tete = [p for p in modele.classifier.parameters() if p.requires_grad]
    ids_tete = {id(p) for p in params_tete}
    params_backbone = [p for p in modele.parameters() if p.requires_grad and id(p) not in ids_tete]
    groupes = [{"params": params_tete, "lr": lr_tete}]
    if params_backbone:
        groupes.append({"params": params_backbone, "lr": lr_backbone})
    return torch.optim.AdamW(groupes, weight_decay=1e-4)


# (étages dégelés, époques, lr tête, lr backbone)
CONFIGS = [
    (0, 3, "3e-3", "3e-4"),
    (1, 3, "3e-3", "3e-4"),
    (2, 3, "3e-3", "3e-4"),
    (4, 3, "3e-3", "3e-4"),
    (2, 6, "3e-3", "3e-4"),
    (2, 6, "3e-3", "1e-4"),
    (3, 3, "3e-3", "3e-4"),
    (4, 6, "3e-3", "3e-4"),
    (4, 6, "3e-3", "1e-4"),
]


def main():
    sortie = Path(__file__).resolve().parent / "configs_finetuning_validation.json"
    resultats = json.loads(sortie.read_text(encoding="utf-8")) if sortie.exists() else []
    deja = {(r["étages dégelés"], r["époques"], r["lr tête"], r["lr backbone"]) for r in resultats}
    img_tr, y_tr, img_va, y_va, _, _, classes = tp.charger_oxford_pets(n_train=30, n_test=15, n_val=10)
    dev = tp.appareil()
    ds_va = tp.DatasetImages(img_va, y_va, tp.transformation(160), pre_redim=184)
    for blocs, epoques, lr_tete, lr_bb in CONFIGS:
        if (blocs, epoques, lr_tete, lr_bb) in deja:
            continue
        # identique à la cellule du notebook
        tp.fixer_graine(0)
        ds_tr = tp.DatasetImages(img_tr, y_tr, tp.transformation(160, augmentation=True), pre_redim=184)
        chargeur = torch.utils.data.DataLoader(ds_tr, batch_size=32, shuffle=True, num_workers=0)
        modele = tp.charger_modele("efficientnet_b0")
        modele.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, len(classes)))
        modele = geler_backbone(modele, blocs).to(dev)
        opt = creer_optimiseur(modele, float(lr_tete), float(lr_bb))
        crit = nn.CrossEntropyLoss(label_smoothing=0.1)
        pertes, accs = [], []
        with tp.Chrono() as c:
            for _ in range(epoques):
                pertes.append(entrainer_une_epoque(modele, chargeur, opt, crit, dev))
                pred, _ = tp.predire(modele, ds_va)
                accs.append(float(np.mean(pred == np.asarray(y_va))))
        r = {"étages dégelés": blocs, "époques": epoques, "lr tête": lr_tete, "lr backbone": lr_bb,
             "paramètres entraînables (M)": round(tp.nombre_parametres(modele, entrainables=True) / 1e6, 2),
             "perte par époque": [round(p, 4) for p in pertes], "accuracy validation par époque": [round(a, 4) for a in accs],
             "accuracy validation finale": round(accs[-1], 4), "durée (s)": round(c.secondes)}
        print(r, flush=True)
        resultats.append(r)
        sortie.write_text(json.dumps(resultats, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
