"""Local embedding and reranking models (fastembed, ONNX), loaded only when first used.

Batch work (indexing document chunks and images) runs on the GPU when ONNX Runtime has a
GPU provider (DirectML on Windows, CUDA on Linux). Single queries stay on the CPU, which is
faster for them: the GPU prepares itself for each new input length. Measured on a GTX 1650:
16 chunks 3.0 s on the CPU and 1.0 s on the GPU; 8 images 2.8 s and 0.7 s; one query 40 ms
on the CPU and 109 ms on the GPU. GPU and CPU vectors agree (cosine 0.99999)."""

import gc
import hashlib
import io
import logging
import math
import re
import threading
from collections import Counter, OrderedDict
from contextlib import nullcontext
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
# GPU providers, preferred in this order; the CPU is always the fallback.
GPU_PROVIDERS = ("CUDAExecutionProvider", "DmlExecutionProvider")
CPU = "CPUExecutionProvider"
log = logging.getLogger("encoders")


def onnx_providers(device: str = "auto") -> list[str]:
    """ONNX Runtime providers for device "auto" (a GPU if there is one), "gpu" or "cpu"."""
    if device == "cpu":
        return [CPU]
    import onnxruntime

    available = onnxruntime.get_available_providers()
    gpu = next((p for p in GPU_PROVIDERS if p in available), None)
    if gpu is None:
        if device == "gpu":
            log.warning("No GPU provider in ONNX Runtime (%s); using the CPU", available)
        return [CPU]
    return [gpu, CPU]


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

    def __init__(self, cache_dir: Path, threads: int = 2, device: str = "cpu"):
        self.cache_dir = str(cache_dir)
        self.threads = threads
        self.batch_providers = onnx_providers(device)  # indexing: the GPU if there is one
        self.on_gpu = self.batch_providers[0] != CPU
        # One batch runs on the GPU at a time: GPU sessions are not shared between threads.
        self._gpu_lock = threading.Lock() if self.on_gpu else nullcontext()
        self._models: dict[tuple[str, bool], object] = {}  # (name, batch) -> model
        # The API and its worker thread share one instance; load each model only once.
        self._lock = threading.Lock()
        self._queries: OrderedDict[tuple[str, str], object] = OrderedDict()
        self._queries_lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings) -> "LocalEncoders":
        return cls(settings.model_dir, settings.model_threads, settings.model_device)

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

    def _get(self, name: str, *, batch: bool = False):
        with self._lock:
            return self._load(name, batch and self.on_gpu)

    def _load(self, name: str, on_gpu: bool):
        key = (name, on_gpu)
        if key not in self._models:
            from fastembed import ImageEmbedding, SparseTextEmbedding, TextEmbedding
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            factory, model = {
                "dense": (TextEmbedding, DENSE_MODEL),
                "sparse": (SparseTextEmbedding, SPARSE_MODEL),
                "rerank": (TextCrossEncoder, RERANK_MODEL),
                "clip_vision": (ImageEmbedding, CLIP_VISION_MODEL),
                "clip_text": (TextEmbedding, CLIP_TEXT_MODEL),
            }[name]
            providers = self.batch_providers if on_gpu else [CPU]
            self._models[key] = factory(
                model, cache_dir=self.cache_dir, threads=self.threads, providers=providers
            )
            log.info("loaded %s on %s", name, providers[0])
        return self._models[key]

    def _batch(self, name: str, run):
        """run(model) for batch work, on the GPU if there is one, one batch at a time."""
        model = self._get(name, batch=True)
        with self._gpu_lock if self.on_gpu else nullcontext():
            return run(model)

    def release(self, *names: str) -> None:
        with self._lock:
            for key in [k for k in self._models if k[0] in names]:
                self._models.pop(key)
        gc.collect()

    def dense(self, texts: list[str]) -> list[list[float]]:
        return self._batch("dense", lambda m: [v.tolist() for v in m.embed(texts, batch_size=16)])

    def dense_query(self, query: str) -> list[float]:
        text = BGE_QUERY_PREFIX + query
        return self._cached_query(
            "dense",
            query,
            lambda: next(iter(self._get("dense").embed([text]))).tolist(),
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
        return self._batch(
            "rerank", lambda m: [float(s) for s in m.rerank(query, texts, batch_size=8)]
        )

    def images(self, images: list[bytes]) -> list[list[float]]:
        from PIL import Image

        pictures = []
        for data in images:
            with Image.open(io.BytesIO(data)) as picture:
                pictures.append(picture.convert("RGB"))
        return self._batch(
            "clip_vision", lambda m: [v.tolist() for v in m.embed(pictures, batch_size=4)]
        )

    def clip_query(self, query: str) -> list[float]:
        return self._cached_query(
            "clip",
            query,
            lambda: next(iter(self._get("clip_text").embed([query]))).tolist(),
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
