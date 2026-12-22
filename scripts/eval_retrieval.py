"""Retrieval benchmark: Recall@K, MRR and nDCG per search mode, plus a permission leak check.

Run from the project root: uv run python -m scripts.eval_retrieval [--check] [--modes ...]

Questions live in eval/retrieval_questions.jsonl. Each lists relevant groups; a chunk
belongs to a group when it comes from that document (and version, if given) and its text
contains every phrase of the group. Labels match text, not chunk ids, so they survive
re-parsing. Recall counts the share of groups found, so comparison questions need all sides.
"""

import argparse
import json
import math
import re
import statistics
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

from sqlalchemy import select

from app.config import get_settings
from app.db.database import Database
from app.db.models import Chunk, Document, DocumentVersion, User
from app.retrieval import qdrant_server
from app.retrieval.encoders import LocalEncoders
from app.retrieval.scope import Scope, access_tag
from app.retrieval.search import MODES, Searcher

QUESTIONS = Path("eval/questions.jsonl")
RESULTS = Path("eval/results")
K = 10


def normalize(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"')
    return re.sub(r"\s+", " ", text.replace("\u201d", '"')).strip().lower()


def matches(group: dict, document: str, version: int, text: str) -> bool:
    documents = group["document"] if isinstance(group["document"], list) else [group["document"]]
    if document not in documents:
        return False
    if "version" in group and group["version"] != version:
        return False
    body = normalize(text)
    # contains: phrases that must all appear, or a list of such lists (any one suffices).
    options = group["contains"] if isinstance(group["contains"][0], list) else [group["contains"]]
    return any(all(normalize(p) in body for p in phrases) for phrases in options)


def load_questions() -> list[dict]:
    """Questions with known sources; unanswerable and permission ones have none."""
    rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line]
    return [q for q in rows if q.get("relevant")]


def scope_for(session, question: dict) -> Scope:
    user = session.scalar(select(User).where(User.name == question.get("user", "admin")))
    return Scope.for_user(session, user, history=question.get("history", False))


def relevant_ids(session, question: dict, scope: Scope) -> list[set[int]]:
    """Chunk ids in scope that belong to each relevant group, found by scanning SQL."""
    rows = session.execute(
        select(Chunk.id, Chunk.text, Document.name, DocumentVersion.number)
        .join(DocumentVersion, Chunk.version_id == DocumentVersion.id)
        .join(Document)
        .where(DocumentVersion.id.in_(scope.version_ids))
    ).all()
    return [
        {cid for cid, text, name, number in rows if matches(g, name, number, text)}
        for g in question["relevant"]
    ]


def dcg(gains: list[int]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def evaluate(searcher, session, questions, modes) -> tuple[dict, dict]:
    per_mode: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        scope = scope_for(session, q)
        groups = relevant_ids(session, q, scope)
        all_relevant = set().union(*groups)
        for mode in modes:
            start = time.perf_counter()
            hits = searcher.search(session, q["question"], scope, k=K, mode=mode)
            latency = time.perf_counter() - start
            ids = [h.chunk_id for h in hits]
            first = next((i + 1 for i, cid in enumerate(ids) if cid in all_relevant), None)
            gains = [int(cid in all_relevant) for cid in ids]
            ideal = dcg([1] * min(K, len(all_relevant)))
            per_mode[mode].append(
                {
                    "id": q["id"],
                    "kind": q["kind"],
                    "recall5": statistics.mean(bool(g & set(ids[:5])) for g in groups),
                    "recall10": statistics.mean(bool(g & set(ids[:10])) for g in groups),
                    "rr": 1 / first if first else 0.0,
                    "ndcg": dcg(gains) / ideal if ideal else 0.0,
                    "latency": latency,
                    "top": [
                        f"{h.document} v{h.version} [{h.chunk_id}] {h.text[:90]}" for h in hits[:3]
                    ],
                }
            )
        print(f"{q['id']} done", flush=True)
    summary = {
        mode: {
            "recall@5": statistics.mean(r["recall5"] for r in rows),
            "recall@10": statistics.mean(r["recall10"] for r in rows),
            "mrr": statistics.mean(r["rr"] for r in rows),
            "ndcg@10": statistics.mean(r["ndcg"] for r in rows),
            "p50_ms": statistics.median(r["latency"] for r in rows) * 1000,
        }
        for mode, rows in per_mode.items()
    }
    return summary, per_mode


def leak_check(searcher, session, questions) -> list[str]:
    """Every hit for a non-admin user must come from a document that user may read."""
    problems = []
    users = session.scalars(select(User).where(User.is_admin.is_(False))).all()
    for user in users:
        allowed = {
            name
            for name, dept in session.execute(select(Document.name, Document.department_id))
            if dept is None or dept == user.department_id
        }
        for history in (False, True):
            scope = Scope.for_user(session, user, history=history)
            for q in questions:
                for mode in ("dense", "bm25", "hybrid"):
                    for h in searcher.search(session, q["question"], scope, k=K, mode=mode):
                        version = session.get(DocumentVersion, h.version_id)
                        tag = access_tag(version.document.department_id)
                        if h.document not in allowed or not scope.allows(h.version_id, tag):
                            problems.append(f"{user.name} saw {h.document} for {q['id']} ({mode})")
                for t in searcher.search_tables(session, q["question"], scope, k=3, mode="hybrid"):
                    if t.document not in allowed:
                        problems.append(f"{user.name} saw table from {t.document} for {q['id']}")
                for im in searcher.search_images(session, q["question"], scope, k=3):
                    if im.document not in allowed:
                        problems.append(f"{user.name} saw image from {im.document} for {q['id']}")
    return problems


def check_labels(session, questions) -> bool:
    ok = True
    for q in questions:
        counts = [len(g) for g in relevant_ids(session, q, scope_for(session, q))]
        flag = "" if all(counts) else "   <-- no matching chunk"
        ok &= all(counts)
        print(f"{q['id']} {q['kind']:8} matching chunks per group: {counts}{flag}")
    return ok


def report(summary: dict, per_mode: dict, leaks: list[str] | None, n: int) -> str:
    lines = [
        f"# Retrieval benchmark ({date.today()}, {n} questions, k={K})",
        "",
        "| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency |",
        "|---|---|---|---|---|---|",
    ]
    for mode, s in summary.items():
        lines.append(
            f"| {mode} | {s['recall@5']:.1%} | {s['recall@10']:.1%} | {s['mrr']:.3f} | "
            f"{s['ndcg@10']:.3f} | {s['p50_ms']:.0f} ms |"
        )
    lines += ["", "Recall@5 by question type:", "", "| Type | n | " + " | ".join(summary) + " |"]
    lines.append("|---|---|" + "---|" * len(summary))
    kinds = sorted({r["kind"] for r in next(iter(per_mode.values()))})
    for kind in kinds:
        cells = []
        for rows in per_mode.values():
            subset = [r["recall5"] for r in rows if r["kind"] == kind]
            cells.append(f"{statistics.mean(subset):.0%}")
        count = sum(1 for r in next(iter(per_mode.values())) if r["kind"] == kind)
        lines.append(f"| {kind} | {count} | " + " | ".join(cells) + " |")
    if leaks is not None:
        lines += ["", f"Permission leak check: {len(leaks)} leaks."]
        lines += [f"- {leak}" for leak in leaks[:20]]
    best = per_mode.get("rerank") or next(iter(per_mode.values()))
    misses = [r for r in best if r["recall5"] < 1]
    if misses:
        lines += ["", "Questions not fully answered in the top 5 (last mode):", ""]
        for r in misses:
            lines.append(f"- {r['id']} recall@5 {r['recall5']:.0%}; top hits:")
            lines += [f"  - {t}" for t in r["top"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="only verify the labels")
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--no-leak-check", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    db = Database(settings.database_url)
    questions = load_questions()
    with db.session() as session:
        if args.check:
            raise SystemExit(0 if check_labels(session, questions) else 1)
        searcher = Searcher(
            qdrant_server.connect(settings),
            LocalEncoders(settings.model_dir, settings.model_threads),
        )
        summary, per_mode = evaluate(searcher, session, questions, args.modes)
        leaks = None if args.no_leak_check else leak_check(searcher, session, questions)
    text = report(summary, per_mode, leaks, len(questions))
    print(text)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "retrieval.md").write_text(text, encoding="utf-8")
    (RESULTS / "retrieval.json").write_text(
        json.dumps({"summary": summary, "questions": per_mode}, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
