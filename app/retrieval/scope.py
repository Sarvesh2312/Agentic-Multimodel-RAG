"""Which document versions a user may search. Resolved in SQL, never by the LLM."""

from dataclasses import dataclass

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.db.models import Document, DocumentVersion, User

PUBLIC = "public"


def access_tag(department_id: int | None) -> str:
    """Stored on every search point, as a second check next to the version filter."""
    return PUBLIC if department_id is None else f"dept:{department_id}"


@dataclass(frozen=True)
class Scope:
    user_id: int
    version_ids: frozenset[int]
    # Access tags the user holds; None for admins, who may read everything.
    access: frozenset[str] | None

    @classmethod
    def for_user(
        cls,
        session: Session,
        user: User,
        *,
        history: bool = False,
        documents: list[str] | None = None,
    ) -> "Scope":
        """Ready versions the user may read: current ones, or all of them with history=True."""
        query = select(DocumentVersion.id).join(Document).where(DocumentVersion.status == "ready")
        if not history:
            query = query.where(DocumentVersion.is_current)
        if documents is not None:
            query = query.where(Document.name.in_(documents))
        if user.is_admin:
            access = None
        else:
            query = query.where(
                or_(Document.department_id.is_(None), Document.department_id == user.department_id)
            )
            access = frozenset({PUBLIC, access_tag(user.department_id)})
        return cls(user.id, frozenset(session.scalars(query).all()), access)

    def only(self, version_ids: frozenset[int]) -> "Scope":
        """This scope narrowed to some of its versions; it can never widen."""
        return Scope(self.user_id, self.version_ids & version_ids, self.access)

    def allows(self, version_id: int, tag: str) -> bool:
        return version_id in self.version_ids and (self.access is None or tag in self.access)
