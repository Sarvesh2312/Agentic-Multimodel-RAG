"""Evidence items: what the answer may cite. Every item points back to its exact source."""

from typing import Literal

from pydantic import BaseModel

from app.retrieval.search import Hit, ImageHit
from app.retrieval.table_sql import SQLResult

MAX_ROWS_SHOWN = 40


class Evidence(BaseModel):
    id: str
    kind: Literal["text", "table", "image", "sql", "web"]
    subtask: str
    document: str
    version: int
    doc_date: str | None
    location: str
    text: str
    chunk_id: int | None = None
    table_id: int | None = None
    image_id: int | None = None
    sql: str | None = None
    url: str | None = None  # web results only
    score: float = 0.0
    edition: str = ""  # the edition the document names ("1.1"), set when stored in a run
    superseded: bool = False  # from a version that a newer upload replaced

    def source_key(self) -> tuple:
        """Two items with the same key are the same source."""
        if self.image_id is not None:  # a figure found by caption text or by image search
            return ("image", self.image_id)
        if self.chunk_id is not None:
            return ("chunk", self.chunk_id)
        if self.url is not None:
            return ("web", self.url)
        return ("sql", self.sql, self.text)

    def label(self) -> str:
        if self.kind == "web":
            return f"web: {self.document} ({self.url})"
        # "stored version", not "v1", and the edition next to it: models read "v1" as the
        # version of the standard inside (CSF 1.1 is stored version 1 of the document).
        parts = [f"stored version {self.version}"]
        if self.edition:
            parts.append(f"edition {self.edition}")
        parts.append(f"dated {self.doc_date}" if self.doc_date else "undated")
        if self.superseded:
            parts.append("superseded")
        return f"{self.document} ({', '.join(parts)}), {self.location}"


def _location(page_start: int | None, page_end: int | None, section: list[str]) -> str:
    if page_start:
        pages = (
            f"p. {page_start}"
            if page_end in (None, page_start)
            else (f"pp. {page_start}-{page_end}")
        )
        return f"{pages}, {' > '.join(section)}" if section else pages
    return f"section {' > '.join(section)}" if section else "no page"


def from_hit(hit: Hit, subtask: str) -> Evidence:
    figure = hit.kind == "image"
    location = _location(hit.page_start, hit.page_end, hit.section)
    if figure:
        location = f"p. {hit.page_start}, figure" if hit.page_start else "figure"
    return Evidence(
        id="",
        kind="table" if hit.kind == "table" else "image" if figure else "text",
        subtask=subtask,
        document=hit.document,
        version=hit.version,
        doc_date=hit.doc_date,
        location=location,
        text=f"[Figure caption] {hit.text}" if figure else hit.text,
        chunk_id=hit.chunk_id,
        table_id=hit.table_id,
        image_id=hit.image_id,
        score=hit.score,
    )


def from_image(hit: ImageHit, subtask: str, version: int, doc_date: str | None) -> Evidence:
    where = f"p. {hit.page}, figure" if hit.page else "figure"
    return Evidence(
        id="",
        kind="image",
        subtask=subtask,
        document=hit.document,
        version=version,
        doc_date=doc_date,
        location=where,
        text=f"[Figure caption] {hit.caption}",
        chunk_id=hit.chunk_id,
        image_id=hit.image_id,
        score=hit.score,
    )


def from_sql(
    result: SQLResult,
    sql: str,
    subtask: str,
    document: str,
    version: int,
    doc_date: str | None,
    tables: list[str],
) -> Evidence:
    lines = [" | ".join(result.columns)]
    lines += [" | ".join("" if v is None else str(v) for v in row) for row in result.rows]
    shown = lines[: MAX_ROWS_SHOWN + 1]
    if len(lines) > len(shown) or result.truncated:
        shown.append("... more rows not shown")
    return Evidence(
        id="",
        kind="sql",
        subtask=subtask,
        document=document,
        version=version,
        doc_date=doc_date,
        location=f"SQL over table {', '.join(repr(t) for t in tables)}",
        text="\n".join(shown),
        sql=sql,
    )
