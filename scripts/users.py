"""Manage users and passwords in the local database.

uv run python -m scripts.users list
uv run python -m scripts.users add dana --department finance [--admin]
uv run python -m scripts.users set-password fiona          (asks for the password)
uv run python -m scripts.users set-password --generate --all --out data/demo-passwords.txt

Generated passwords are written only to --out (in data/, which git ignores), never printed.
"""

import argparse
import getpass
import secrets
from pathlib import Path

from sqlalchemy import select

from app.api import auth
from app.config import get_settings
from app.db.database import Database
from app.db.models import Credential, Department, User
from app.ingestion.service import department_id_for


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    add = commands.add_parser("add")
    add.add_argument("name")
    add.add_argument("--department")
    add.add_argument("--admin", action="store_true")
    setpw = commands.add_parser("set-password")
    setpw.add_argument("names", nargs="*")
    setpw.add_argument("--all", action="store_true", help="every user")
    setpw.add_argument("--generate", action="store_true", help="random passwords")
    setpw.add_argument("--out", type=Path, default=Path("data/demo-passwords.txt"))
    args = parser.parse_args()

    db = Database(get_settings().database_url)
    with db.session() as session:
        if args.command == "list":
            for user in session.scalars(select(User).order_by(User.name)):
                department = user.department_id and session.get(Department, user.department_id)
                has_password = session.get(Credential, user.id) is not None
                print(
                    f"{user.name:12} {department.name if department else '-':10} "
                    f"{'admin' if user.is_admin else 'member':7} "
                    f"{'password set' if has_password else 'no password'}"
                )
            return

        if args.command == "add":
            if session.scalar(select(User).where(User.name == args.name)):
                raise SystemExit(f"User {args.name!r} exists.")
            session.add(
                User(
                    name=args.name,
                    department_id=department_id_for(session, args.department),
                    is_admin=args.admin,
                )
            )
            session.commit()
            print(f"Added {args.name}. Set a password with: set-password {args.name}")
            return

        query = select(User).order_by(User.name)
        if not args.all:
            if not args.names:
                raise SystemExit("Name users or pass --all.")
            query = query.where(User.name.in_(args.names))
        users = session.scalars(query).all()
        missing = set(args.names) - {u.name for u in users}
        if missing:
            raise SystemExit(f"Unknown users: {', '.join(sorted(missing))}")
        lines = []
        for user in users:
            if args.generate:
                password = secrets.token_urlsafe(12)
                lines.append(f"{user.name}: {password}")
            else:
                password = getpass.getpass(f"New password for {user.name}: ")
            auth.set_password(session, user, password)
        if lines:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"Set {len(lines)} passwords; written to {args.out}")
        else:
            print(f"Set {len(users)} password(s).")


if __name__ == "__main__":
    main()
