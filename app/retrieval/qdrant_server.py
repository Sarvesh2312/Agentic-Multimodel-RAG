"""Start and stop the native Qdrant server that holds the search index.

uv run python -m app.retrieval.qdrant_server start|stop|status
"""

import os
import subprocess
import sys
import time
from urllib.parse import urlparse

from qdrant_client import QdrantClient

from app.config import Settings, get_settings


def _pid_file(settings: Settings):
    return settings.data_dir / "qdrant.pid"


def is_up(settings: Settings) -> bool:
    try:
        client = QdrantClient(url=settings.qdrant_url, timeout=2, check_compatibility=False)
        client.get_collections()
        return True
    except Exception:
        return False


def ensure_running(settings: Settings | None = None, wait_s: float = 30) -> None:
    """Start the server in the background if it is not answering. It outlives this process."""
    settings = settings or get_settings()
    if is_up(settings):
        return
    if not settings.qdrant_manage:
        deadline = time.time() + wait_s
        while time.time() < deadline:
            time.sleep(1)
            if is_up(settings):
                return
        raise RuntimeError(f"Qdrant is not answering at {settings.qdrant_url}")
    exe = settings.qdrant_exe.resolve()
    if not exe.exists():
        raise FileNotFoundError(f"Qdrant server not found at {exe}")
    url = urlparse(settings.qdrant_url)
    storage = settings.qdrant_storage.resolve()
    storage.mkdir(parents=True, exist_ok=True)
    env = os.environ | {
        "QDRANT__SERVICE__HOST": url.hostname or "127.0.0.1",
        "QDRANT__SERVICE__HTTP_PORT": str(url.port or 6333),
        "QDRANT__SERVICE__GRPC_PORT": str((url.port or 6333) + 1),
        "QDRANT__STORAGE__STORAGE_PATH": str(storage / "storage"),
        "QDRANT__STORAGE__SNAPSHOTS_PATH": str(storage / "snapshots"),
        "QDRANT__TELEMETRY_DISABLED": "true",
    }
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    log = open(storage / "qdrant.log", "ab")  # noqa: SIM115 - handed to the child process
    process = subprocess.Popen(
        [str(exe)], cwd=storage, env=env, stdout=log, stderr=log, creationflags=flags
    )
    _pid_file(settings).write_text(str(process.pid))
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if is_up(settings):
            return
        if process.poll() is not None:
            raise RuntimeError(f"Qdrant exited at startup; see {storage / 'qdrant.log'}")
        time.sleep(0.5)
    raise TimeoutError("Qdrant did not answer in time")


def stop(settings: Settings | None = None) -> bool:
    """Stop the server this module started (by its recorded PID)."""
    import psutil

    settings = settings or get_settings()
    pid_file = _pid_file(settings)
    if not pid_file.exists():
        return False
    pid = int(pid_file.read_text())
    pid_file.unlink()
    try:
        process = psutil.Process(pid)
        if "qdrant" not in process.name().lower():
            return False  # the PID was reused by another program
        process.terminate()
        process.wait(timeout=20)
        return True
    except psutil.NoSuchProcess:
        return False


def connect(settings: Settings | None = None) -> QdrantClient:
    settings = settings or get_settings()
    ensure_running(settings)
    return QdrantClient(url=settings.qdrant_url, timeout=60)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    s = get_settings()
    if command == "start":
        ensure_running(s)
        print("running at", s.qdrant_url)
    elif command == "stop":
        print("Stopped Qdrant." if stop(s) else "Qdrant not started by this project; left alone.")
    else:
        print("up" if is_up(s) else "down", s.qdrant_url)
