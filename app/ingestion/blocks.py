"""Format-independent output of the parsers, in reading order."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Heading:
    text: str
    level: int
    page: int | None = None


@dataclass
class Paragraph:
    text: str
    page: int | None = None


@dataclass
class TableBlock:
    grid: list[list[Any]]
    page: int | None = None
    page_end: int | None = None
    title: str | None = None


@dataclass
class ImageBlock:
    data: bytes
    extension: str
    width: int
    height: int
    page: int | None = None
    caption_hint: str | None = None
    is_page_scan: bool = False


Block = Heading | Paragraph | TableBlock | ImageBlock


@dataclass
class ParsedDocument:
    blocks: list[Block]
    page_count: int | None = None
    warnings: list[str] = field(default_factory=list)


class BadDocument(Exception):
    """The file cannot be opened as its type says. Retrying will not help."""
