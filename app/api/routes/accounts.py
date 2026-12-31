"""Login, logout and user accounts."""

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import select

from app.api import auth
from app.api.dependencies import (
    AdminDep,
    CredentialsDep,
    ServicesDep,
    SessionDep,
    UserDep,
    enforce_limit,
)
from app.api.presenters import user_out
from app.api.schemas import LoginRequest, LoginResponse, NewUser, UserOut
from app.db.models import User
from app.ingestion.service import department_id_for

router = APIRouter(tags=["accounts"])


@router.get("/health")
def health(request: Request, services: ServicesDep) -> dict:
    return {"status": "ok", "worker": request.app.state.run_worker and services.worker is not None}


@router.post("/auth/login", response_model=LoginResponse)
def login(body: LoginRequest, session: SessionDep, services: ServicesDep) -> LoginResponse:
    enforce_limit(services, "login", f"name:{body.name}")  # guessing one password is slow
    token = auth.login(session, body.name, body.password)
    if token is None:
        raise HTTPException(401, "Wrong name or password.")
    user = auth.user_for_token(session, token)
    return LoginResponse(token=token, user=user_out(session, user))


@router.post("/auth/logout", status_code=204)
def logout(session: SessionDep, credentials: CredentialsDep) -> None:
    if credentials:
        auth.logout(session, credentials.credentials)


@router.get("/me", response_model=UserOut)
def me(user: UserDep, session: SessionDep) -> UserOut:
    return user_out(session, user)


@router.get("/users", response_model=list[UserOut])
def users(_admin: AdminDep, session: SessionDep) -> list[UserOut]:
    return [user_out(session, u) for u in session.scalars(select(User).order_by(User.name))]


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(body: NewUser, _admin: AdminDep, session: SessionDep) -> UserOut:
    if session.scalar(select(User).where(User.name == body.name)):
        raise HTTPException(409, f"User {body.name!r} exists.")
    user = User(
        name=body.name,
        department_id=department_id_for(session, body.department),
        is_admin=body.is_admin,
    )
    session.add(user)
    session.flush()
    auth.set_password(session, user, body.password)
    return user_out(session, user)
