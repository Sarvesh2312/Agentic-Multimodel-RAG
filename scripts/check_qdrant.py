"""Check filtered hybrid search (dense + sparse + RRF) in embedded and server mode.

Run from the project root: uv run python -m scripts.check_qdrant
"""

import os
import random
import subprocess
import tempfile
import time
from pathlib import Path

import psutil
from qdrant_client import QdrantClient, models

SERVER = Path("data/qdrant-server/qdrant.exe")
HTTP_PORT, GRPC_PORT = 6343, 6344  # off the defaults, so no running instance is touched
POINTS, DIM = 2_000, 1024


def exercise(client: QdrantClient) -> str:
    rng = random.Random(0)
    vectors = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(POINTS)]
    client.create_collection(
        "check",
        vectors_config={"dense": models.VectorParams(size=DIM, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    start = time.time()
    for i in range(0, POINTS, 100):
        client.upsert(
            "check",
            [
                models.PointStruct(
                    id=j,
                    vector={
                        "dense": vectors[j],
                        "bm25": models.SparseVector(indices=[j % 50, 100 + j], values=[1.0, 1.0]),
                    },
                    payload={"department": "hr" if j % 2 else "it"},
                )
                for j in range(i, i + 100)
            ],
            wait=True,
        )
    insert_s = time.time() - start

    only_it = models.Filter(
        must=[models.FieldCondition(key="department", match=models.MatchValue(value="it"))]
    )
    start = time.time()
    for _ in range(10):
        hits = client.query_points(
            "check",
            prefetch=[
                models.Prefetch(query=vectors[42], using="dense", filter=only_it, limit=30),
                models.Prefetch(
                    query=models.SparseVector(indices=[142], values=[1.0]),
                    using="bm25",
                    filter=only_it,
                    limit=30,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=10,
        ).points
    query_ms = (time.time() - start) * 100
    assert hits[0].id == 42
    assert all(h.payload["department"] == "it" for h in hits)
    return f"insert {insert_s:.1f}s, query {query_ms:.0f}ms"


def main() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        client = QdrantClient(path=f"{tmp}/embedded")
        print("embedded:", exercise(client), flush=True)
        client.close()

        env = os.environ | {
            "QDRANT__SERVICE__HOST": "127.0.0.1",
            "QDRANT__SERVICE__HTTP_PORT": str(HTTP_PORT),
            "QDRANT__SERVICE__GRPC_PORT": str(GRPC_PORT),
            "QDRANT__STORAGE__STORAGE_PATH": f"{tmp}/storage",
            "QDRANT__STORAGE__SNAPSHOTS_PATH": f"{tmp}/snapshots",
            "QDRANT__TELEMETRY_DISABLED": "true",
        }
        server = subprocess.Popen(
            [str(SERVER.resolve())],
            cwd=tmp,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            client = QdrantClient(url=f"http://127.0.0.1:{HTTP_PORT}", timeout=30)
            for _ in range(60):
                try:
                    client.get_collections()
                    break
                except Exception:
                    if server.poll() is not None:
                        raise RuntimeError("Qdrant server exited during startup") from None
                    time.sleep(0.5)
            result = exercise(client)
            ram = psutil.Process(server.pid).memory_info().rss / 2**20
            print(f"server: {result}, RAM {ram:.0f} MB")
            client.close()
        finally:
            server.terminate()
            server.wait(timeout=20)


if __name__ == "__main__":
    main()
