"""FastAPI dependencies: the shared services, a database session, the logged-in user and
rate limits. Every request acts as the logged-in user; what they may read is resolved from
the database for each call, never taken from the request."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.api import auth
from app.api.services import ApiServices
from app.db.models import User

bearer = HTTPBearer(auto_error=False)


def get_services(request: Request) -> ApiServices:
    return request.app.state.services


ServicesDep = Annotated[ApiServices, Depends(get_services)]
CredentialsDep = Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]


def db_session(services: ServicesDep) -> Iterator[Session]:
    with services.db.session() as session:
        yield session


SessionDep = Annotated[Session, Depends(db_session)]


def current_user(session: SessionDep, credentials: CredentialsDep) -> User:
    user = auth.user_for_token(session, credentials.credentials) if credentials else None
    if user is None:
        raise HTTPException(401, "Log in first.", headers={"WWW-Authenticate": "Bearer"})
    return user


UserDep = Annotated[User, Depends(current_user)]


def admin_user(user: UserDep) -> User:
    if not user.is_admin:
        raise HTTPException(403, "Only admins may do this.")
    return user


AdminDep = Annotated[User, Depends(admin_user)]


def enforce_limit(services: ApiServices, action: str, key: object) -> None:
    """Raise 429 when this user (or other key) made too many requests of this kind."""
    wait = services.limiter.check(action, key)
    if wait is not None:
        raise HTTPException(
            429,
            f"Too many {action} requests. Try again in {wait:.0f} s.",
            headers={"Retry-After": str(max(1, round(wait)))},
        )
