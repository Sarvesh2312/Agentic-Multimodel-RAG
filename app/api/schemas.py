"""Request and response bodies of the HTTP API."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    name: str
    password: str


class UserOut(BaseModel):
    id: int
    name: str
    department: str | None
    is_admin: bool


class LoginResponse(BaseModel):
    token: str
    user: UserOut


class NewUser(BaseModel):
    name: str = Field(min_length=2, max_length=100, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8)
    department: str | None = None
    is_admin: bool = False


class VersionOut(BaseModel):
    id: int
    number: int
    filename: str
    size: int
    doc_date: str | None
    status: str
    error: str | None
    is_current: bool
    warnings: list[str]
    created_at: datetime
    jobs: list[dict[str, Any]] = []
    source_url: str | None = None  # set for versions fetched from a web page


class DocumentOut(BaseModel):
    id: int
    name: str
    department: str | None
    versions: list[VersionOut]


class UrlRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)
    document_name: str | None = Field(None, max_length=300)
    department: str | None = None
    doc_date: str | None = Field(None, pattern=r"^\d{4}(-\d{2}(-\d{2})?)?$")


class TranscriptOut(BaseModel):
    text: str  # empty when no speech was heard
    model: str
    seconds: float


class UploadResponse(BaseModel):
    document: str
    version_id: int
    version: int
    created: bool  # False when the same content was already uploaded


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)  # "hi" is a valid message
    conversation_id: int | None = None
    mode: Literal["agent", "baseline"] = "agent"
    # When the documents do not answer: may the agent use general knowledge and the web?
    outside: bool = False


class QueryResponse(BaseModel):
    message_id: int
    conversation_id: int
    result: dict[str, Any]


class MessageOut(BaseModel):
    id: int
    conversation_id: int
    question: str
    standalone_question: str
    mode: str
    status: str
    answer: str
    created_at: datetime
    feedback: int | None = None
    result: dict[str, Any] | None = None


class ConversationOut(BaseModel):
    id: int
    title: str
    created_at: datetime
    messages: list[MessageOut] = []


class FeedbackRequest(BaseModel):
    rating: Literal[1, -1]
    comment: str = Field(default="", max_length=2000)
