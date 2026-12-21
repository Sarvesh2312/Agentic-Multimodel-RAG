"""Passwords (scrypt, standard library) and bearer-token sessions stored as hashes."""

import hashlib
import hmac
import secrets
from datetime import timedelta

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db.models import AuthSession, Credential, User, utcnow

SCRYPT = {"n": 2**14, "r": 8, "p": 1}
SESSION_HOURS = 12
MIN_PASSWORD = 8


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **SCRYPT)
    return f"scrypt${SCRYPT['n']}${SCRYPT['r']}${SCRYPT['p']}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, digest = stored.split("$")
        actual = hashlib.scrypt(
            password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual.hex(), digest)


def set_password(session: Session, user: User, password: str) -> None:
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"password must have at least {MIN_PASSWORD} characters")
    credential = session.get(Credential, user.id)
    if credential is None:
        session.add(Credential(user_id=user.id, password_hash=hash_password(password)))
    else:
        credential.password_hash = hash_password(password)
        credential.updated_at = utcnow()
    # A new password ends every existing login.
    session.execute(delete(AuthSession).where(AuthSession.user_id == user.id))
    session.commit()


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def login(session: Session, name: str, password: str) -> str | None:
    user = session.scalar(select(User).where(User.name == name))
    credential = session.get(Credential, user.id) if user else None
    if credential is None:
        # Same work as a real check, so timing does not reveal which names exist.
        verify_password(password, hash_password("x" * MIN_PASSWORD))
        return None
    if not verify_password(password, credential.password_hash):
        return None
    token = secrets.token_urlsafe(32)
    session.add(
        AuthSession(
            token_hash=_token_hash(token),
            user_id=user.id,
            expires_at=utcnow() + timedelta(hours=SESSION_HOURS),
        )
    )
    session.commit()
    return token


def user_for_token(session: Session, token: str) -> User | None:
    record = session.get(AuthSession, _token_hash(token))
    if record is None or record.expires_at < utcnow():
        return None
    return session.get(User, record.user_id)


def logout(session: Session, token: str) -> None:
    session.execute(delete(AuthSession).where(AuthSession.token_hash == _token_hash(token)))
    session.commit()
