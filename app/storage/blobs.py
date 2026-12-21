"""Content-addressed file storage. A local folder now; the interface fits S3 or MinIO later."""

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Protocol


class BlobStore(Protocol):
    def put(self, data: bytes, extension: str = "") -> str: ...

    def get(self, key: str) -> bytes: ...


class LocalBlobStore:
    def __init__(self, root: Path | str):
        self.root = Path(root)

    def put(self, data: bytes, extension: str = "") -> str:
        extension = re.sub(r"[^a-z0-9]", "", extension.lower())[:10]
        digest = hashlib.sha256(data).hexdigest()
        key = f"{digest[:2]}/{digest}{'.' + extension if extension else ''}"
        path = self.root / key
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            # Write then rename, so a crash never leaves a partial file under a valid key.
            fd, tmp = tempfile.mkstemp(dir=path.parent)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp, path)
        return key

    def get(self, key: str) -> bytes:
        if not re.fullmatch(r"[0-9a-f]{2}/[0-9a-f]{64}(\.[a-z0-9]{1,10})?", key):
            raise ValueError(f"invalid blob key: {key!r}")
        return (self.root / key).read_bytes()
