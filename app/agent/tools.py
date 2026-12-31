"""Research tools, one per kind of content (Strategy pattern).

A plan step names its tool ("text", "table" or "image"); the researcher looks it up in
`build_tools` and calls `retrieve`. Each tool returns evidence and whether that evidence
looks sufficient, so the researcher knows when to stop trying other wordings.
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from app.agent import prompts
from app.agent.evidence import Evidence, from_hit, from_image, from_sql
from app.agent.run import LLM_FAILURES, Limits, Run
from app.agent.schemas import SQLDraft, SubTask
from app.db.models import DocumentVersion
from app.retrieval.scope import Scope
from app.retrieval.search import Searcher
from app.retrieval.table_sql import SCHEMA_DOC, SQLRefused, TableSQL

STOPWORDS = frozenset(
    "the and for with from that this what which how did does was were are has have its "
    "their our about into than between across over under per all any".split()
)


def key_terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9][a-z0-9.\-]*[a-z0-9]|[a-z0-9]", text.lower())
    return {w for w in words if (len(w) >= 3 or w.isdigit()) and w not in STOPWORDS}


def term_coverage(query: str, items: list[Evidence]) -> float:
    """Share of the query's key terms found in one of the top three items (best item)."""
    terms = key_terms(query)
    if not terms or not items:
        return 0.0
    best = 0.0
    for item in items[:3]:
        found = key_terms(f"{item.document} {item.location} {item.text}")
        best = max(best, len(terms & found) / len(terms))
    return best


@dataclass
class Retrieval:
    items: list[Evidence]
    sufficient: bool
    info: dict[str, Any] = field(default_factory=dict)  # shown in the trace


class ResearchTool(ABC):
    def __init__(self, searcher: Searcher, limits: Limits):
        self.searcher = searcher
        self.limits = limits

    @abstractmethod
    def retrieve(self, run: Run, task: SubTask, query: str, scope: Scope) -> Retrieval: ...


class TextSearch(ResearchTool):
    """Hybrid search over passages; enough when the top results hold the query's terms."""

    def retrieve(self, run: Run, task: SubTask, query: str, scope: Scope) -> Retrieval:
        hits = self.searcher.search(run.session, query, scope, k=self.limits.text_k)
        items = [from_hit(h, task.id) for h in hits]
        coverage = term_coverage(query, items)
        return Retrieval(
            items, coverage >= self.limits.sufficient_coverage, {"coverage": round(coverage, 2)}
        )


class TableCalculation(TextSearch):
    """Text search, then one SQL query over the cells of the best matching tables. The SQL
    result is the step's main evidence; the passages stay as context."""

    def __init__(self, searcher: Searcher, limits: Limits, table_sql: TableSQL):
        super().__init__(searcher, limits)
        self.table_sql = table_sql

    def retrieve(self, run: Run, task: SubTask, query: str, scope: Scope) -> Retrieval:
        found = super().retrieve(run, task, query, scope)
        computed = self._compute(run, task, query, scope, found.info)
        if computed is None:
            return found
        return Retrieval([computed, *found.items[:3]], True, found.info)

    def _compute(
        self, run: Run, task: SubTask, query: str, scope: Scope, info: dict
    ) -> Evidence | None:
        tables = self.searcher.search_tables(run.session, query, scope, k=self.limits.table_k)
        info["tables"] = [f"{t.table_id} {t.title!r} ({t.document})" for t in tables]
        if not tables:
            return None
        prompt = (
            f"{SCHEMA_DOC}\n\nCandidate tables:\n<document>\n{prompts.tables_block(tables)}\n"
            f"</document>\n\nStep: {task.goal}\nSearch query: {query}\n"
            f"Original question: {run.question}"
        )
        error = None
        for _ in range(2):  # one repair after a refused or empty query
            text = prompt
            if error is not None:
                text += f"\n\nYour previous SQL:\n{info['sql'][-1]}\nIt failed: {error}\nFix it."
            try:
                draft = run.ask("write sql", text, SQLDraft, prompts.SQL_SYSTEM)
            except LLM_FAILURES as exc:
                info["sql_error"] = str(exc)
                return None
            sql = draft.sql.strip()
            if not sql:
                info["sql_declined"] = draft.reason or "no table has the item"
                return None
            info.setdefault("sql", []).append(sql)
            try:
                result = self.table_sql.run(sql, scope)
            except SQLRefused as exc:
                error = str(exc)
                info.setdefault("sql_errors", []).append(error)
                continue
            if not result.rows:
                error = "the query returned no rows; check the exact labels"
                info.setdefault("sql_errors", []).append(error)
                continue
            used = [t for t in tables if re.search(rf"\b{t.table_id}\b", sql)] or tables[:1]
            first = used[0]
            version = run.session.get(DocumentVersion, first.version_id)
            return from_sql(
                result,
                sql,
                task.id,
                " / ".join(dict.fromkeys(t.document for t in used)),
                version.number,
                first.doc_date,
                [t.title for t in used],
            )
        return None


class ImageSearch(ResearchTool):
    """Figures by CLIP and caption search, topped up with passages; enough when a figure
    was found."""

    def retrieve(self, run: Run, task: SubTask, query: str, scope: Scope) -> Retrieval:
        images = self.searcher.search_images(run.session, query, scope, k=self.limits.image_k)
        items = [image_evidence(run.session, hit, task.id) for hit in images]
        hits = self.searcher.search(run.session, query, scope, k=self.limits.text_k - len(items))
        items += [from_hit(h, task.id) for h in hits]
        return Retrieval(items, bool(images), {"images": len(images)})


def image_evidence(session: Session, hit, subtask: str) -> Evidence:
    version = session.get(DocumentVersion, hit.version_id)
    return from_image(hit, subtask, version.number, version.doc_date)


def build_tools(searcher: Searcher, limits: Limits, table_sql: TableSQL) -> dict[str, ResearchTool]:
    """The tool for each name a plan step may use."""
    return {
        "text": TextSearch(searcher, limits),
        "table": TableCalculation(searcher, limits, table_sql),
        "image": ImageSearch(searcher, limits),
    }
