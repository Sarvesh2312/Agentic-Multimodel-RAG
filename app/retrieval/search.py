"""Text, image and table search over Qdrant, limited to what a user may read.

Permissions are enforced twice: as a Qdrant filter (version ids and access tags from SQL),
and again when hits are loaded from SQL, so a stale index entry can never leak.
"""

from dataclasses import dataclass, field
from typing import Literal

from qdrant_client import QdrantClient, models
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Chunk, DocumentVersion, ImageRecord, TableCell, TableRecord
from app.retrieval.encoders import Encoders
from app.retrieval.index import CHUNKS, IMAGES
from app.retrieval.scope import Scope, access_tag

Mode = Literal["dense", "bm25", "hybrid", "rerank"]
MODES: tuple[Mode, ...] = ("dense", "bm25", "hybrid", "rerank")
RRF_K = 60


@dataclass
class Hit:
    chunk_id: int
    score: float
    kind: str
    text: str
    context: str
    document: str
    version_id: int
    version: int
    doc_date: str | None
    section: list[str]
    page_start: int | None
    page_end: int | None
    table_id: int | None = None
    image_id: int | None = None


@dataclass
class ImageHit:
    image_id: int
    score: float
    caption: str
    kind: str | None
    page: int | None
    blob_key: str
    document: str
    version_id: int
    chunk_id: int | None


@dataclass
class TableHit:
    table_id: int
    score: float
    title: str
    document: str
    version_id: int
    doc_date: str | None
    columns: list[str]
    row_labels: list[str] = field(default_factory=list)
    pages: tuple[int | None, int | None] = (None, None)


def scope_filter(scope: Scope, kinds: list[str] | None = None) -> models.Filter:
    must: list[models.Condition] = [
        models.FieldCondition(
            key="version_id", match=models.MatchAny(any=sorted(scope.version_ids))
        )
    ]
    if scope.access is not None:
        must.append(
            models.FieldCondition(key="access", match=models.MatchAny(any=sorted(scope.access)))
        )
    if kinds:
        must.append(models.FieldCondition(key="kind", match=models.MatchAny(any=kinds)))
    return models.Filter(must=must)


class Searcher:
    def __init__(
        self,
        client: QdrantClient,
        encoders: Encoders,
        candidates: int = 40,
        rerank_top: int = 20,
    ):
        self.client = client
        self.encoders = encoders
        self.candidates = candidates
        self.rerank_top = rerank_top

    # Text --------------------------------------------------------------------------------

    def search(
        self,
        session: Session,
        query: str,
        scope: Scope,
        *,
        k: int = 10,
        mode: Mode = "hybrid",
        kinds: list[str] | None = None,
    ) -> list[Hit]:
        if not scope.version_ids or not query.strip():
            return []
        flt = scope_filter(scope, kinds)
        limit = self.rerank_top if mode == "rerank" else k
        if mode == "dense":
            points = self.client.query_points(
                CHUNKS,
                query=self.encoders.dense_query(query),
                using="dense",
                query_filter=flt,
                limit=limit,
            ).points
        elif mode == "bm25":
            s = self.encoders.sparse_query(query)
            points = self.client.query_points(
                CHUNKS,
                query=models.SparseVector(indices=s.indices, values=s.values),
                using="bm25",
                query_filter=flt,
                limit=limit,
            ).points
        else:
            s = self.encoders.sparse_query(query)
            points = self.client.query_points(
                CHUNKS,
                prefetch=[
                    models.Prefetch(
                        query=self.encoders.dense_query(query),
                        using="dense",
                        filter=flt,
                        limit=self.candidates,
                    ),
                    models.Prefetch(
                        query=models.SparseVector(indices=s.indices, values=s.values),
                        using="bm25",
                        filter=flt,
                        limit=self.candidates,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
            ).points
        hits = self._load(session, [(int(p.id), p.score) for p in points], scope)
        if mode == "rerank" and hits:
            scores = self.encoders.rerank(query, [f"{h.context}\n{h.text}" for h in hits])
            for hit, score in zip(hits, scores, strict=True):
                hit.score = score
            hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]

    def _load(self, session: Session, scored: list[tuple[int, float]], scope: Scope) -> list[Hit]:
        if not scored:
            return []
        rows = session.execute(
            select(Chunk, DocumentVersion)
            .join(DocumentVersion, Chunk.version_id == DocumentVersion.id)
            .where(Chunk.id.in_([cid for cid, _ in scored]))
        ).all()
        by_id = {c.id: (c, v) for c, v in rows}
        hits = []
        for cid, score in scored:
            if cid not in by_id:
                continue  # deleted since it was indexed
            c, v = by_id[cid]
            if not scope.allows(v.id, access_tag(v.document.department_id)):
                continue
            hits.append(
                Hit(
                    chunk_id=c.id,
                    score=score,
                    kind=c.kind,
                    text=c.text,
                    context=c.context,
                    document=v.document.name,
                    version_id=v.id,
                    version=v.number,
                    doc_date=v.doc_date,
                    section=c.section,
                    page_start=c.page_start,
                    page_end=c.page_end,
                    table_id=c.table_id,
                    image_id=c.image_id,
                )
            )
        return hits

    # Images ------------------------------------------------------------------------------

    def search_images(
        self, session: Session, query: str, scope: Scope, *, k: int = 5
    ) -> list[ImageHit]:
        """CLIP text-to-image similarity fused (RRF) with search over the image captions."""
        if not scope.version_ids:
            return []
        by_clip = self.client.query_points(
            IMAGES,
            query=self.encoders.clip_query(query),
            using="clip",
            query_filter=scope_filter(scope),
            limit=k * 2,
        ).points
        by_caption = self.search(session, query, scope, k=k * 2, mode="hybrid", kinds=["image"])
        fused: dict[int, float] = {}
        for rank, p in enumerate(by_clip):
            fused[int(p.id)] = fused.get(int(p.id), 0) + 1 / (RRF_K + rank + 1)
        for rank, h in enumerate(by_caption):
            fused[h.image_id] = fused.get(h.image_id, 0) + 1 / (RRF_K + rank + 1)
        records = {
            im.id: im
            for im in session.scalars(select(ImageRecord).where(ImageRecord.id.in_(fused)))
        }
        chunk_ids = dict(
            session.execute(select(Chunk.image_id, Chunk.id).where(Chunk.image_id.in_(fused))).all()
        )
        hits = []
        for image_id, score in sorted(fused.items(), key=lambda x: x[1], reverse=True):
            im = records.get(image_id)
            if im is None or im.status != "captioned":
                continue
            version = session.get(DocumentVersion, im.version_id)
            if not scope.allows(version.id, access_tag(version.document.department_id)):
                continue
            hits.append(
                ImageHit(
                    image_id=im.id,
                    score=score,
                    caption=im.caption or "",
                    kind=im.kind,
                    page=im.page,
                    blob_key=im.blob_key,
                    document=version.document.name,
                    version_id=version.id,
                    chunk_id=chunk_ids.get(im.id),
                )
            )
        return hits[:k]

    # Tables ------------------------------------------------------------------------------

    def search_tables(
        self, session: Session, query: str, scope: Scope, *, k: int = 5, mode: Mode = "hybrid"
    ) -> list[TableHit]:
        """Find tables by their chunk text; returns their layout for the SQL tool."""
        hits = self.search(session, query, scope, k=k * 3, mode=mode, kinds=["table"])
        tables: dict[int, TableHit] = {}
        for h in hits:
            if h.table_id is None or h.table_id in tables:
                continue  # a long table has several chunks; keep its best one
            record = session.get(TableRecord, h.table_id)
            labels = session.scalars(
                select(TableCell.row_label)
                .where(TableCell.table_id == record.id)
                .group_by(TableCell.row_index, TableCell.row_label)
                .order_by(TableCell.row_index)
                .limit(40)
            ).all()
            tables[h.table_id] = TableHit(
                table_id=record.id,
                score=h.score,
                title=record.title,
                document=h.document,
                version_id=h.version_id,
                doc_date=h.doc_date,
                columns=record.columns,
                row_labels=list(labels),
                pages=(record.page_start, record.page_end),
            )
            if len(tables) == k:
                break
        return list(tables.values())
