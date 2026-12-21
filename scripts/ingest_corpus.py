"""Add the demo corpus and process it. Safe to re-run: unchanged files are skipped.

Run from the project root: uv run python -m scripts.ingest_corpus [--no-captions]
"""

import argparse
import logging
import time
from pathlib import Path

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
USERS = [("admin", None, True), ("fiona", "finance", False), ("sam", "security", False)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-captions", action="store_true", help="skip image captioning jobs")
    parser.add_argument("--no-index", action="store_true", help="skip search indexing jobs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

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


def _seed_users(session) -> None:
    from app.ingestion.service import _department_id

    for name, department, is_admin in USERS:
        if session.scalar(select(User).where(User.name == name)) is None:
            session.add(
                User(
                    name=name, department_id=_department_id(session, department), is_admin=is_admin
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
