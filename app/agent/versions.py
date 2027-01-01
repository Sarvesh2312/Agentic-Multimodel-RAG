"""Document versions as the agent sees them: which edition each stored version is, and which
superseded versions a question asks about.

A document's stored version counts its uploads ("NIST Cybersecurity Framework", stored
version 1), while questions name editions ("CSF 1.1"). Without the edition, models could not
tell that stored version 1 is CSF 1.1: the planner left old versions out of the search and
the judge refused correct answers as "from v1, not CSF 1.1". So each version's edition is
read from its own text, shown next to every piece of evidence, and used in code to decide
when superseded versions must be searched. As elsewhere: the planner proposes, code decides.
"""

import re
from collections import Counter
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document, DocumentVersion
from app.retrieval.scope import Scope

# "Version 1.1", "v2.0", "Release 3.2", "Revision 1.0" or "(CSF) 2.0".
EDITION = re.compile(
    r"\b(?:version|v\.?|release|edition|revision|rev\.)\s*(\d+(?:\.\d+)+)\b"
    r"|\((?:[A-Z]{2,6})\)\s+(\d+\.\d+)\b",
    re.IGNORECASE,
)
EDITION_CHUNKS = 12  # the opening chunks, where a document names its edition
NO_EDITION = ""  # stored once looked for and not found, so it is not looked for again
OLDER_VERSION = re.compile(
    r"\b(previous|prior|earlier|older|old|original|first|superseded)\s+"
    r"(version|edition|release|revision)s?\b",
    re.IGNORECASE,
)


def detect_edition(texts: list[str]) -> str:
    """The edition number a document names most often in its opening text, or ""."""
    found = Counter(m.group(1) or m.group(2) for text in texts for m in EDITION.finditer(text))
    return found.most_common(1)[0][0] if found else NO_EDITION


@dataclass(frozen=True)
class VersionInfo:
    version_id: int
    document: str
    number: int
    doc_date: str | None
    current: bool
    edition: str  # "" when the document names none

    def describe(self) -> str:
        """For prompts: "stored version 1, edition 1.1, dated 2018-04-16, superseded"."""
        parts = [f"stored version {self.number}"]
        if self.edition:
            parts.append(f"edition {self.edition}")
        parts.append(f"dated {self.doc_date}" if self.doc_date else "undated")
        parts.append("current" if self.current else "superseded")
        return ", ".join(parts)


def readable_versions(session: Session, scope: Scope) -> list[VersionInfo]:
    """Every version in the scope, with its edition (read from its text the first time)."""
    rows = session.execute(
        select(DocumentVersion, Document.name)
        .join(Document)
        .where(DocumentVersion.id.in_(scope.version_ids))
        .order_by(Document.name, DocumentVersion.number)
    ).all()
    found_new = False
    for version, _name in rows:
        if version.edition is None:
            texts = session.scalars(
                select(Chunk.text)
                .where(Chunk.version_id == version.id, Chunk.kind == "text")
                .order_by(Chunk.ordinal)
                .limit(EDITION_CHUNKS)
            ).all()
            version.edition = detect_edition(list(texts))
            found_new = True
    if found_new:
        session.commit()
    return [
        VersionInfo(v.id, name, v.number, v.doc_date, v.is_current, v.edition or NO_EDITION)
        for v, name in rows
    ]


def asked_old_versions(question: str, versions: list[VersionInfo]) -> frozenset[int]:
    """Superseded versions the question asks about: by edition ("CSF 1.1", "version 1.1"),
    or all of them for "the previous version" and the like."""
    old = [v for v in versions if not v.current]
    if OLDER_VERSION.search(question):
        return frozenset(v.version_id for v in old)
    named = set()
    for v in old:
        if v.edition and re.search(rf"(?<![\d.]){re.escape(v.edition)}(?![\d.]*\d)", question):
            named.add(v.version_id)
    return frozenset(named)
