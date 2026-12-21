"""Read-only SQL over table cells, limited to the versions a user may read.

Guards, in order:
1. The database is opened read-only (mode=ro), so no statement can write.
2. The cells of permitted versions are copied into a temporary table `cells` before any
   user SQL runs. It is the only table a query may read; the authorizer refuses all others.
3. The authorizer allows SELECT and a fixed list of functions; PRAGMA, ATTACH and the rest
   are refused.
4. One statement per call (sqlite3 refuses more), a time limit and a row limit.
"""

import sqlite3
import time
from dataclasses import dataclass

from app.retrieval.scope import Scope

CELLS = "cells"
COPY_SQL = """
CREATE TEMP TABLE cells AS
SELECT
    c.table_id,
    t.title AS table_title,
    d.name AS document,
    v.number AS version,
    v.doc_date,
    t.page_start AS page,
    c.row_index,
    c.row_label,
    c.col_index,
    c.column_label,
    c.value_text,
    c.value_num
FROM main.table_cells c
JOIN main.tables t ON t.id = c.table_id
JOIN main.document_versions v ON v.id = c.version_id
JOIN main.documents d ON d.id = v.document_id
WHERE c.version_id IN ({ids})
"""
SCHEMA_DOC = """\
Table cells(table_id, table_title, document, version, doc_date, page, row_index, row_label,
           col_index, column_label, value_text, value_num)
One row per table cell. row_label is the row's label, with parent groups joined by " > "
(e.g. "Revenue > Product"). column_label is the column header (e.g. "2025").
value_num is the parsed number (NULL for text); value_text is the cell as printed.
Numbers in financial tables are usually in millions; check table_title."""

ALLOWED_FUNCTIONS = frozenset(
    "abs avg coalesce count group_concat ifnull iif instr length like lower ltrim max min "
    "nullif printf replace round rtrim substr substring sum total trim upper glob "
    "date strftime".split()
)


class SQLRefused(Exception):
    pass


@dataclass
class SQLResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool


def _authorizer(action: int, arg1, arg2, db, inner) -> int:
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        # db is None for CTE results; every real table is reported with its schema name.
        if db is None or (db == "temp" and arg1 == CELLS):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and arg2 and arg2.lower() in ALLOWED_FUNCTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_RECURSIVE:
        return sqlite3.SQLITE_OK  # bounded by the time limit
    return sqlite3.SQLITE_DENY


class TableSQL:
    def __init__(self, db_path: str, max_rows: int = 200, timeout_s: float = 3.0):
        self.db_path = db_path
        self.max_rows = max_rows
        self.timeout_s = timeout_s

    def run(self, sql: str, scope: Scope) -> SQLResult:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
        try:
            ids = ",".join(str(int(i)) for i in sorted(scope.version_ids)) or "NULL"
            conn.execute(COPY_SQL.format(ids=ids))
            conn.set_authorizer(_authorizer)
            deadline = time.monotonic() + self.timeout_s
            conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
            try:
                cursor = conn.execute(sql)
                rows = cursor.fetchmany(self.max_rows + 1)
            except sqlite3.DatabaseError as exc:
                message = str(exc)
                if "interrupted" in message:
                    message = f"query took longer than {self.timeout_s}s"
                raise SQLRefused(message) from exc
            except sqlite3.ProgrammingError as exc:  # e.g. more than one statement
                raise SQLRefused(str(exc)) from exc
            if cursor.description is None:
                raise SQLRefused("only SELECT queries are allowed")
            columns = [d[0] for d in cursor.description]
            return SQLResult(columns, rows[: self.max_rows], len(rows) > self.max_rows)
        finally:
            conn.close()
