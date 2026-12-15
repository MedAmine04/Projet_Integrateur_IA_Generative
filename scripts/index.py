"""Indexe un ou plusieurs PDF en ligne de commande (même traitement que l'application locale).

  python scripts/index.py data/pdfs/guide.pdf [autre.pdf] [--force]

Nécessite le serveur de calcul (adresses dans .env). Après l'indexation, relancez l'API pour qu'elle voie le nouvel index.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maintidoc.indexing import index_pdf                 # noqa: E402
from maintidoc.services import build_services            # noqa: E402


def main(argv: list[str]) -> int:
    force = "--force" in argv
    files = [Path(a) for a in argv if not a.startswith("--")]
    if not files:
        print(__doc__)
        return 2
    s = build_services()
    if not s.compute.is_up():
        print("Serveur de calcul injoignable : vérifiez EMBED_BASE_URL / EMBED_API_KEY dans .env (adresses Colab à jour).")
        return 1
    for f in files:
        if not f.is_file():
            print(f"Fichier introuvable : {f}")
            return 1
        res = index_pdf(f, s.compute, s.store, s.vision if s.vision.is_up() else None, force=force,
                        progress=lambda frac, msg: print(f"\r{f.name} : {int(frac * 100):3d} % {msg:<40}", end="", flush=True))
        print(f"\n{f.name} : {'déjà indexé' if res.get('skipped') else 'indexé'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
