"""Administration des comptes (à lancer sur le serveur, jamais exposé par l'API).

  python scripts/admin.py users
  python scripts/admin.py add-user ID "Nom affiché" technician "MB-AMG-C43-01,MB-AMG-C43-03"   (équipements : liste ou *)
  python scripts/admin.py set-password ID            (saisie masquée)
  python scripts/admin.py link-code ID               (code Telegram à usage unique, valable 15 minutes)
  python scripts/admin.py disable ID | enable ID | revoke ID
"""
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maintidoc.accounts import AccountError, Accounts          # noqa: E402
from maintidoc.config import MAINTENANCE_DB                    # noqa: E402
from maintidoc.maintenance.store import Store                  # noqa: E402


def main(argv: list[str]) -> int:
    acc, cmd = Accounts(Store(MAINTENANCE_DB)), (argv[0] if argv else "")
    try:
        if cmd == "users":
            for u in acc.users():
                print(f"{u['user_id']:<16} {u['role']:<11} {'actif' if u['active'] else 'DÉSACTIVÉ':<9} "
                      f"{'mot de passe' if u['has_password'] else 'sans mot de passe':<18} {u['equipments']}")
        elif cmd == "add-user" and len(argv) == 5:
            acc.add_user(argv[1], argv[2], argv[3], [e.strip() for e in argv[4].split(",") if e.strip()])
            print("Utilisateur enregistré.")
        elif cmd == "set-password" and len(argv) == 2:
            pw = getpass.getpass("Mot de passe : ")
            if pw != getpass.getpass("Confirmer : "):
                print("Les deux saisies diffèrent.")
                return 1
            acc.set_password(argv[1], pw)
            print("Mot de passe défini ; les sessions web ouvertes sont révoquées.")
        elif cmd == "link-code" and len(argv) == 2:
            print(f"Code : {acc.create_link_code(argv[1])}   (15 min, usage unique)\nÀ envoyer au bot :  /link CODE")
        elif cmd in ("disable", "enable") and len(argv) == 2:
            acc.set_active(argv[1], cmd == "enable")
            print("Compte mis à jour.")
        elif cmd == "revoke" and len(argv) == 2:
            acc.revoke_sessions(argv[1])
            print("Sessions révoquées.")
        else:
            print(__doc__)
            return 2
    except AccountError as exc:
        print(f"Erreur : {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
