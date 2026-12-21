"""Measure load time, speed, memory and a basic quality check for each local ONNX model.

Each model runs in its own process, one at a time, so the numbers do not mix.
Run from the project root: uv run python -m scripts.bench_models [name ...]
"""

import json
import subprocess
import sys
import time

import psutil

CACHE_DIR = "data/models"
THREADS = 2
TIMEOUT_S = 300

# name: (kind, fastembed model id, download size in MB)
MODELS = {
    "bm25": ("sparse", "Qdrant/bm25", 10),
    "bge-small": ("text", "BAAI/bge-small-en-v1.5", 67),
    "nomic-text-q": ("text", "nomic-ai/nomic-embed-text-v1.5-Q", 130),
    "bge-base": ("text", "BAAI/bge-base-en-v1.5", 210),
    "minilm-rerank": ("rerank", "Xenova/ms-marco-MiniLM-L-6-v2", 80),
    "jina-turbo-rerank": ("rerank", "jinaai/jina-reranker-v1-turbo-en", 150),
    "bge-m3-rerank-int8": ("rerank", "BAAI/bge-reranker-v2-m3-int8", 570),
    "nomic-vision-q": ("image", "nomic-ai/nomic-embed-vision-v1.5-Q", 100),
    "clip-vision": ("image", "Qdrant/clip-ViT-B-32-vision", 340),
}

QUERY = "What is the maximum size of the database connection pool?"
RELEVANT = "The application uses PgBouncer with a maximum pool size of 100 connections."
DISTRACTORS = [
    "Employees can claim travel expenses within 30 days of the trip.",
    "The cooling system uses two redundant pumps on the third floor.",
    "Quarterly revenue grew by 12 percent compared with the previous year.",
    "Swimming pools must be cleaned every week during the summer.",
]
FILLER = " Section 4.2 describes the database infrastructure in more detail." * 12


def run_one(name: str) -> dict:
    import numpy as np

    kind, model_id, _ = MODELS[name]
    passages = [RELEVANT, *DISTRACTORS]
    batch = [f"{i}. {RELEVANT}{FILLER}" for i in range(64)]
    start = time.time()

    if kind in ("text", "sparse"):
        from fastembed import SparseTextEmbedding, TextEmbedding

        cls = TextEmbedding if kind == "text" else SparseTextEmbedding
        model = cls(model_id, cache_dir=CACHE_DIR, threads=THREADS)

        def quality() -> bool:
            if kind == "sparse":
                query = next(iter(model.query_embed(QUERY)))
                docs = list(model.embed(passages))
                scores = [
                    sum(v for i, v in zip(d.indices, d.values, strict=True) if i in query.indices)
                    for d in docs
                ]
            else:
                query = next(iter(model.query_embed(QUERY)))
                docs = np.array(list(model.embed(passages)))
                scores = list(docs @ query)
            return int(np.argmax(scores)) == 0

        def work() -> int:
            return len(list(model.embed(batch, batch_size=16)))

    elif kind == "rerank":
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        model = TextCrossEncoder(model_id, cache_dir=CACHE_DIR, threads=THREADS)
        batch = batch[:30]

        def quality() -> bool:
            return int(np.argmax(list(model.rerank(QUERY, passages)))) == 0

        def work() -> int:
            return len(list(model.rerank(QUERY, batch, batch_size=8)))

    else:
        from fastembed import ImageEmbedding
        from PIL import Image

        model = ImageEmbedding(model_id, cache_dir=CACHE_DIR, threads=THREADS)
        images = [Image.new("RGB", (640, 480), (i * 10, 80, 120)) for i in range(16)]
        batch = images

        def quality() -> bool:
            vectors = list(model.embed(images[:2]))
            return all(np.isfinite(v).all() for v in vectors)

        def work() -> int:
            return len(list(model.embed(images, batch_size=8)))

    load_s = time.time() - start
    ok = quality()  # also warms the model up
    start = time.time()
    count = work()
    memory = psutil.Process().memory_info()
    return {
        "name": name,
        "load_s": round(load_s, 1),
        "items_per_s": round(count / (time.time() - start), 1),
        "peak_ram_mb": round(getattr(memory, "peak_wset", memory.rss) / 2**20),
        "quality_ok": ok,
    }


def main() -> None:
    if sys.argv[1:2] == ["--one"]:
        print("RESULT " + json.dumps(run_one(sys.argv[2])))
        return
    for name in sys.argv[1:] or MODELS:
        needed_mb = 250 + int(MODELS[name][2] * 2.5)
        free_mb = psutil.virtual_memory().available >> 20
        if free_mb < needed_mb:
            print(f"{name} SKIPPED: {free_mb} MB RAM free, need {needed_mb}", flush=True)
            continue
        proc = subprocess.Popen(
            [sys.executable, "-m", "scripts.bench_models", "--one", name],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            stdout, stderr = proc.communicate(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            # The venv launcher starts a child interpreter; stop the whole tree.
            parent = psutil.Process(proc.pid)
            for process in [*parent.children(recursive=True), parent]:
                try:
                    process.kill()
                except psutil.NoSuchProcess:
                    pass
            proc.communicate()
            print(f"{name} TIMED OUT after {TIMEOUT_S}s (likely swapping)", flush=True)
            continue
        lines = [x for x in stdout.splitlines() if x.startswith("RESULT ")]
        print(lines[0][7:] if lines else f"{name} FAILED: {stderr[-600:]}", flush=True)


if __name__ == "__main__":
    main()
