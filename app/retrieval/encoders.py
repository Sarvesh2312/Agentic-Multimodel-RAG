"""Local embedding and reranking models (fastembed, ONNX on CPU), loaded only when first used."""

import gc
import hashlib
import io
import math
import re
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DENSE_DIM = 384
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
CLIP_VISION_MODEL = "Qdrant/clip-ViT-B-32-vision"
CLIP_TEXT_MODEL = "Qdrant/clip-ViT-B-32-text"
CLIP_DIM = 512
# BGE models are trained with this instruction in front of short queries.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@dataclass
class Sparse:
    indices: list[int]
    values: list[float]


class Encoders(Protocol):
    def dense(self, texts: list[str]) -> list[list[float]]: ...
    def dense_query(self, query: str) -> list[float]: ...
    def sparse(self, texts: list[str]) -> list[Sparse]: ...
    def sparse_query(self, query: str) -> Sparse: ...
    def rerank(self, query: str, texts: list[str]) -> list[float]: ...
    def images(self, images: list[bytes]) -> list[list[float]]: ...
    def clip_query(self, query: str) -> list[float]: ...
    def release(self, *names: str) -> None: ...
    def warm_up(self) -> None: ...


# Models every question uses: loaded when the API starts, not on the first question.
QUERY_MODELS = ("dense", "sparse", "clip_text")
QUERY_CACHE_SIZE = 512  # recent query vectors kept; one question searches a query often


class LocalEncoders:
    """fastembed models. Each loads on first use; release() frees one to save RAM."""

    def __init__(self, cache_dir: Path, threads: int = 2):
        self.cache_dir = str(cache_dir)
        self.threads = threads
        self._models: dict[str, object] = {}
        # The API and its worker thread share one instance; load each model only once.
        self._lock = threading.Lock()
        self._queries: OrderedDict[tuple[str, str], object] = OrderedDict()
        self._queries_lock = threading.Lock()

    def warm_up(self) -> None:
        """Load the query models now (the text model takes about 10 s on this laptop)."""
        for name in QUERY_MODELS:
            self._get(name)

    def _cached_query(self, model: str, query: str, encode):
        """A query's vector, reused: the same query is searched by several tools and
        retries within one question."""
        key = (model, query)
        with self._queries_lock:
            if key in self._queries:
                self._queries.move_to_end(key)
                return self._queries[key]
        vector = encode()
        with self._queries_lock:
            self._queries[key] = vector
            if len(self._queries) > QUERY_CACHE_SIZE:
                self._queries.popitem(last=False)
        return vector

    def _get(self, name: str):
        with self._lock:
            return self._load(name)

    def _load(self, name: str):
        if name not in self._models:
            from fastembed import ImageEmbedding, SparseTextEmbedding, TextEmbedding
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            factory, model = {
                "dense": (TextEmbedding, DENSE_MODEL),
                "sparse": (SparseTextEmbedding, SPARSE_MODEL),
                "rerank": (TextCrossEncoder, RERANK_MODEL),
                "clip_vision": (ImageEmbedding, CLIP_VISION_MODEL),
                "clip_text": (TextEmbedding, CLIP_TEXT_MODEL),
            }[name]
            self._models[name] = factory(model, cache_dir=self.cache_dir, threads=self.threads)
        return self._models[name]

    def release(self, *names: str) -> None:
        with self._lock:
            for name in names:
                self._models.pop(name, None)
        gc.collect()

    def dense(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._get("dense").embed(texts, batch_size=16)]

    def dense_query(self, query: str) -> list[float]:
        return self._cached_query(
            "dense",
            query,
            lambda: next(iter(self._get("dense").embed([BGE_QUERY_PREFIX + query]))).tolist(),
        )

    def sparse(self, texts: list[str]) -> list[Sparse]:
        return [
            Sparse(e.indices.tolist(), e.values.tolist())
            for e in self._get("sparse").embed(texts, batch_size=64)
        ]

    def sparse_query(self, query: str) -> Sparse:
        e = next(iter(self._get("sparse").query_embed(query)))
        return Sparse(e.indices.tolist(), e.values.astype(float).tolist())

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._get("rerank").rerank(query, texts, batch_size=8)]

    def images(self, images: list[bytes]) -> list[list[float]]:
        from PIL import Image

        pictures = []
        for data in images:
            with Image.open(io.BytesIO(data)) as picture:
                pictures.append(picture.convert("RGB"))
        return [v.tolist() for v in self._get("clip_vision").embed(pictures, batch_size=4)]

    def clip_query(self, query: str) -> list[float]:
        return self._cached_query(
            "clip", query, lambda: next(iter(self._get("clip_text").embed([query]))).tolist()
        )


WORD = re.compile(r"[a-z0-9]+")


def _bucket(token: str, size: int) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest()) % size


class FakeEncoders:
    """Deterministic bag-of-words vectors for tests; no models are loaded."""

    def __init__(self):
        self.reranked: list[str] = []

    def _bow(self, text: str, size: int) -> list[float]:
        vector = [0.0] * size
        for token in WORD.findall(text.lower()):
            vector[_bucket(token, size)] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def dense(self, texts):
        return [self._bow(t, DENSE_DIM) for t in texts]

    def dense_query(self, query):
        return self._bow(query, DENSE_DIM)

    def sparse(self, texts):
        out = []
        for text in texts:
            counts = Counter(_bucket(t, 2**20) for t in WORD.findall(text.lower()))
            out.append(Sparse(list(counts), [float(c) for c in counts.values()]))
        return out

    def sparse_query(self, query):
        return self.sparse([query])[0]

    def rerank(self, query, texts):
        self.reranked.append(query)
        words = set(WORD.findall(query.lower()))
        return [float(len(words & set(WORD.findall(t.lower())))) for t in texts]

    def images(self, images):
        return [self._bow(hashlib.sha256(data).hexdigest(), CLIP_DIM) for data in images]

    def clip_query(self, query):
        return self._bow(query, CLIP_DIM)

    def release(self, *names):
        pass

    def warm_up(self):
        pass
