"""Keep Qdrant in step with the chunks and images in SQL, one document version at a time.

Two collections:
- chunks: dense (bge-small) and sparse (BM25) vectors of "context + text" per chunk
- images: CLIP image vectors of captioned images, for text-to-image search

Each point carries version_id and an access tag, which every search filters on. A hash of
what was embedded is stored too, so a sync only re-embeds what changed.
"""

import hashlib
import logging
from dataclasses import dataclass

from qdrant_client import QdrantClient, models
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Chunk, DocumentVersion, ImageRecord
from app.retrieval.encoders import CLIP_DIM, DENSE_DIM, Encoders
from app.retrieval.scope import access_tag
from app.storage.blobs import BlobStore

log = logging.getLogger("index")
CHUNKS = "chunks"
IMAGES = "images"
BATCH = 32


def embed_text(chunk: Chunk) -> str:
    return f"{chunk.context}\n{chunk.text}"


def ensure_collections(client: QdrantClient) -> None:
    if not client.collection_exists(CHUNKS):
        client.create_collection(
            CHUNKS,
            vectors_config={
                "dense": models.VectorParams(size=DENSE_DIM, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
    if not client.collection_exists(IMAGES):
        client.create_collection(
            IMAGES,
            vectors_config={
                "clip": models.VectorParams(size=CLIP_DIM, distance=models.Distance.COSINE)
            },
        )
    for name in (CHUNKS, IMAGES):
        for field, schema in (
            ("version_id", models.PayloadSchemaType.INTEGER),
            ("access", models.PayloadSchemaType.KEYWORD),
            ("kind", models.PayloadSchemaType.KEYWORD),
        ):
            client.create_payload_index(name, field, schema)


@dataclass
class SyncResult:
    added: int = 0
    removed: int = 0
    images_added: int = 0
    images_removed: int = 0


def _version_filter(version_id: int) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="version_id", match=models.MatchValue(value=version_id))]
    )


def _stored_hashes(client: QdrantClient, collection: str, version_id: int) -> dict[int, str]:
    hashes, offset = {}, None
    while True:
        points, offset = client.scroll(
            collection,
            scroll_filter=_version_filter(version_id),
            with_payload=["hash"],
            with_vectors=False,
            limit=256,
            offset=offset,
        )
        hashes.update({int(p.id): p.payload.get("hash", "") for p in points})
        if offset is None:
            return hashes


def _digest(*parts: object) -> str:
    return hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()[:16]


def sync_version(
    session: Session,
    client: QdrantClient,
    encoders: Encoders,
    blobs: BlobStore,
    version_id: int,
) -> SyncResult:
    """Make Qdrant match SQL for one version. Safe to repeat; only changes are embedded."""
    ensure_collections(client)
    version = session.get(DocumentVersion, version_id)
    tag = access_tag(version.document.department_id)
    result = SyncResult()

    chunks = session.scalars(select(Chunk).where(Chunk.version_id == version_id)).all()
    wanted = {c.id: (c, _digest(embed_text(c), tag, c.kind)) for c in chunks}
    stored = _stored_hashes(client, CHUNKS, version_id)
    stale = [pid for pid in stored if pid not in wanted]
    todo = [(c, h) for cid, (c, h) in wanted.items() if stored.get(cid) != h]
    if stale:
        client.delete(CHUNKS, models.PointIdsList(points=stale), wait=True)
    for i in range(0, len(todo), BATCH):
        batch = todo[i : i + BATCH]
        texts = [embed_text(c) for c, _ in batch]
        dense, sparse = encoders.dense(texts), encoders.sparse(texts)
        client.upsert(
            CHUNKS,
            [
                models.PointStruct(
                    id=c.id,
                    vector={
                        "dense": d,
                        "bm25": models.SparseVector(indices=s.indices, values=s.values),
                    },
                    payload={
                        "chunk_id": c.id,
                        "version_id": version_id,
                        "document_id": version.document_id,
                        "access": tag,
                        "kind": c.kind,
                        "hash": h,
                    },
                )
                for (c, h), d, s in zip(batch, dense, sparse, strict=True)
            ],
            wait=True,
        )
        log.info("version %s: embedded %s/%s chunks", version_id, i + len(batch), len(todo))
    result.added, result.removed = len(todo), len(stale)

    images = session.scalars(
        select(ImageRecord).where(
            ImageRecord.version_id == version_id, ImageRecord.status == "captioned"
        )
    ).all()
    wanted_images = {im.id: (im, _digest(im.sha256, tag)) for im in images}
    stored = _stored_hashes(client, IMAGES, version_id)
    stale = [pid for pid in stored if pid not in wanted_images]
    todo_images = [(im, h) for iid, (im, h) in wanted_images.items() if stored.get(iid) != h]
    if stale:
        client.delete(IMAGES, models.PointIdsList(points=stale), wait=True)
    if todo_images:
        for i in range(0, len(todo_images), 8):
            batch = todo_images[i : i + 8]
            vectors = encoders.images([blobs.get(im.blob_key) for im, _ in batch])
            client.upsert(
                IMAGES,
                [
                    models.PointStruct(
                        id=im.id,
                        vector={"clip": v},
                        payload={
                            "image_id": im.id,
                            "version_id": version_id,
                            "document_id": version.document_id,
                            "access": tag,
                            "kind": im.kind or "other",
                            "hash": h,
                        },
                    )
                    for (im, h), v in zip(batch, vectors, strict=True)
                ],
                wait=True,
            )
        encoders.release("clip_vision")  # the largest model; only needed here
    result.images_added, result.images_removed = len(todo_images), len(stale)
    return result
