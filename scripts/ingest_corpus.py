"""Add the demo corpus and process it. Safe to re-run: unchanged files are skipped.

Run from the project root: uv run python -m scripts.ingest_corpus [--no-captions]
Missing files are downloaded from their public sources and checked against SHA-256 hashes.
"""

import argparse
import hashlib
import logging
import time
from pathlib import Path

import httpx
from sqlalchemy import func, select

from app.db.models import Chunk, Document, DocumentVersion, ImageRecord, Job, TableRecord, User
from app.ingestion.pipeline import queue_index
from app.ingestion.service import add_file
from app.worker import build_worker

CORPUS = Path("data/corpus")

# (file, document name, department, date). Files sharing a document name become versions.
MANIFEST = [
    ("msft_annual_report_2024.docx", "Microsoft Annual Report 2024", "finance", "2024-06-30"),
    ("msft_annual_report_2025.docx", "Microsoft Annual Report 2025", "finance", "2025-06-30"),
    ("msft_financials_fy24q4.xlsx", "Microsoft Financial Statements FY24", "finance", "2024-06-30"),
    ("msft_financials_fy25q4.xlsx", "Microsoft Financial Statements FY25", "finance", "2025-06-30"),
    ("nist_csf_v1.1_2018.pdf", "NIST Cybersecurity Framework", "security", "2018-04-16"),
    ("nist_csf_v2.0_2024.pdf", "NIST Cybersecurity Framework", "security", "2024-02-26"),
    ("nist_sp800-207_zero_trust.pdf", "NIST SP 800-207 Zero Trust Architecture", None, "2020-08"),
]
MSFT = "https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp"
NIST = "https://nvlpubs.nist.gov/nistpubs"
SOURCES = {  # file: (url, sha256)
    "msft_annual_report_2024.docx": (
        f"{MSFT}/2024_Annual_Report",
        "d0f695941c0889f7e7df22ecbb59208676a45e4c68547ab7a7bd3fc6263fd825",
    ),
    "msft_annual_report_2025.docx": (
        f"{MSFT}/2025_AnnualReport.docx",
        "889d2269af07d7309491327a90ec6a488350e2a918af8a5c16e5896054ae362b",
    ),
    "msft_financials_fy24q4.xlsx": (
        f"{MSFT}/FinancialStatementFY24Q4",
        "c8731b30114f64328c865974809a88306931199f3f76098b03c9606a91c551d9",
    ),
    "msft_financials_fy25q4.xlsx": (
        f"{MSFT}/FinancialStatementFY25q4",
        "8650d557ae44d8cd55d6f7554eb22d48b6fac78ff328cb53f0456e2a053fc667",
    ),
    "nist_csf_v1.1_2018.pdf": (
        f"{NIST}/CSWP/NIST.CSWP.04162018.pdf",
        "0f3ca796610ab024cbc3484cbd6799e19b4d9159d3634972a2a76af83f15fb92",
    ),
    "nist_csf_v2.0_2024.pdf": (
        f"{NIST}/CSWP/NIST.CSWP.29.pdf",
        "3c31f46fee98cac0c4323453e5109291a213b4de7fef8c058af9bf67f717433c",
    ),
    "nist_sp800-207_zero_trust.pdf": (
        f"{NIST}/SpecialPublications/NIST.SP.800-207.pdf",
        "0290d6ece24874287316f4bf430fef770aa4ec08a2227c8f2c1e5b2ff975e03d",
    ),
}
USERS = [("admin", None, True), ("fiona", "finance", False), ("sam", "security", False)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-captions", action="store_true", help="skip image captioning jobs")
    parser.add_argument("--no-index", action="store_true", help="skip search indexing jobs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    fetch_missing()
    worker = build_worker()
    with worker.db.session() as session:
        for filename, name, department, doc_date in MANIFEST:
            result = add_file(
                session,
                worker.blobs,
                (CORPUS / filename).read_bytes(),
                filename,
                document_name=name,
                department=department,
                doc_date=doc_date,
            )
            state = "added" if result.created else "unchanged"
            print(f"{state:9} {name} v{result.version.number} ({filename})")
            # Process in order, so the newer file of a document becomes the current version.
            worker.run_until_idle(kinds=("parse",))
        _seed_users(session)
        if not args.no_index:
            # Incremental, so cheap when nothing changed; catches versions parsed before
            # indexing existed or while Qdrant was down.
            for version_id in session.scalars(
                select(DocumentVersion.id).where(DocumentVersion.status == "ready")
            ):
                queue_index(session, version_id)
            session.commit()

    start = time.time()
    kinds = ("parse",) + (() if args.no_captions else ("caption",))
    worker.run_until_idle(kinds=kinds + (() if args.no_index else ("index",)))
    print(f"processing took {time.time() - start:.0f}s\n")
    _summary(worker)
    if not args.no_index:
        from app.retrieval.index import CHUNKS, IMAGES

        client, _ = worker.index
        chunks, images = client.count(CHUNKS).count, client.count(IMAGES).count
        print(f"search index: {chunks} chunks, {images} images")


def fetch_missing() -> None:
    """Download corpus files that are not on disk yet; refuse any whose hash differs."""
    CORPUS.mkdir(parents=True, exist_ok=True)
    for filename, (url, sha256) in SOURCES.items():
        path = CORPUS / filename
        if path.exists():
            continue
        print(f"downloading {filename}")
        data = httpx.get(url, follow_redirects=True, timeout=120).raise_for_status().content
        if hashlib.sha256(data).hexdigest() != sha256:
            raise SystemExit(f"{filename}: the downloaded file changed upstream; not using it")
        path.write_bytes(data)


def _seed_users(session) -> None:
    from app.ingestion.service import department_id_for

    for name, department, is_admin in USERS:
        if session.scalar(select(User).where(User.name == name)) is None:
            session.add(
                User(
                    name=name,
                    department_id=department_id_for(session, department),
                    is_admin=is_admin,
                )
            )
    session.commit()


def _summary(worker) -> None:
    with worker.db.session() as session:
        versions = session.scalars(
            select(DocumentVersion).join(Document).order_by(Document.name, DocumentVersion.number)
        ).all()
        print(
            f"{'document':45} {'v':>2} {'status':8} {'cur':3} {'pages':>5} {'chunks':>6} "
            f"{'tables':>6} {'images':>6} {'captioned':>9}"
        )
        for v in versions:

            def count(model, *where, version_id=v.id):
                return session.scalar(
                    select(func.count())
                    .select_from(model)
                    .where(model.version_id == version_id, *where)
                )

            print(
                f"{v.document.name[:45]:45} {v.number:>2} {v.status:8} "
                f"{'yes' if v.is_current else '':3} "
                f"{v.page_count or '-':>5} {count(Chunk):>6} {count(TableRecord):>6} "
                f"{count(ImageRecord, ImageRecord.status != 'skipped'):>6} "
                f"{count(ImageRecord, ImageRecord.status == 'captioned'):>9}"
            )
            for warning in v.warnings or []:
                print(f"    warning: {warning}")
            if v.error:
                print(f"    error: {v.error}")
        jobs = session.execute(
            select(Job.kind, Job.status, func.count()).group_by(Job.kind, Job.status)
        ).all()
        print("\njobs: " + ", ".join(f"{k} {s}: {n}" for k, s, n in jobs))
        failed = session.scalars(
            select(Job).where(Job.status.in_(["failed", "queued"]), Job.error.is_not(None))
        ).all()
        for job in failed:
            print(f"  job {job.id} {job.kind} {job.status} after {job.attempts}: {job.error[:300]}")


if __name__ == "__main__":
    main()
