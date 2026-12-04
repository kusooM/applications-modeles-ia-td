"""Projet Usine 4.0 : relance toute l'étude, des données jusqu'aux résultats sur le test.

    uv run python projet/pipeline.py              # à partir des sauvegardes (moins de 15 minutes sur CPU)
    uv run python projet/pipeline.py --chrono     # remesure aussi les temps de traitement sur cette machine

Avec les sauvegardes de projet/sauvegardes/ (poids des modèles retenus, grilles de réglage), rien n'est
réentraîné. Pour tout refaire, supprimez le fichier correspondant : le code d'entraînement est appelé à la
place (environ 20 minutes par détecteur YOLO sur CPU, voir README).

Résultats : projet/resultats/*.json (un fichier par partie), figures dans projet/resultats/figures/.
"""
from __future__ import annotations

import argparse
import time

import commun as c


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chrono", action="store_true", help="remesurer les temps de traitement (environ 1 min)")
    parser.add_argument("--parties", default="123", help="parties à lancer, par exemple 13 (la 2 demande la 1)")
    args = parser.parse_args()
    debut = time.perf_counter()
    c.tp.fixer_graine(0)

    import figures

    if "1" in args.parties or "2" in args.parties:
        import inspection

        p1 = inspection.lancer(chronometrer=args.chrono)
        figures.inspection(p1)
        if "2" in args.parties:
            import defauts_rares

            defauts_rares.lancer(p1)
            figures.defauts_rares()
    if "3" in args.parties:
        import maintenance

        figures.maintenance(maintenance.lancer())
    duree = time.perf_counter() - debut
    (c.RESULTATS / "duree_pipeline.txt").write_text(f"{duree / 60:.1f} min\n", encoding="utf-8")
    c.journal(f"Terminé en {duree / 60:.1f} min. Résultats dans {c.RESULTATS}")


if __name__ == "__main__":
    main()
