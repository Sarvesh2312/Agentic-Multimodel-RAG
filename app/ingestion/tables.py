"""Turn a raw grid of cells into labelled rows and columns.

Financial tables usually have title rows, one or more header rows (e.g. a period spanning
two year columns), indented row labels under group rows ("Revenue:" > "Product") and
spacer or currency-symbol columns. Text tables (no numbers) use the first row as header.
"""

import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

SYMBOL_ONLY = re.compile(r"^[\s$€£%()]*$")
NUMBER = re.compile(r"^[-−]?\d+(\.\d+)?$")


@dataclass
class TableRow:
    label: str  # group path, e.g. "Revenue > Total revenue"
    values: list[str]  # aligned with TableModel.columns
    numbers: list[float | None]


@dataclass
class TableModel:
    kind: str  # "numeric" or "text"
    title: str
    notes: list[str]
    columns: list[str]
    rows: list[TableRow]


def to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return str(int(value)) if value.is_integer() else f"{value:g}"
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time() == datetime.min.time() else str(value)
    if isinstance(value, date):
        return value.isoformat()
    return str(value).replace("\xa0", " ").rstrip()


def parse_number(value: Any) -> float | None:
    """Parse 1,234 / (1,234) / $ 12.5 / 12% / -3; None for anything else."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return None if isinstance(value, float) and math.isnan(value) else float(value)
    text = str(value).replace("\xa0", " ").strip()
    negative = text.startswith("(") and text.endswith(")")
    text = text.strip("()").replace("$", "").replace("€", "").replace("£", "")
    text = text.replace(",", "").replace("%", "").replace(" ", "").replace("−", "-")
    if not NUMBER.match(text):
        return None
    number = float(text)
    return -number if negative else number


def normalize_table(grid: list[list[Any]], title: str = "") -> TableModel | None:
    """Return a labelled table, or None when the grid is not really a table."""
    texts = [[to_text(v) for v in row] for row in grid]
    width = max((len(r) for r in texts), default=0)
    texts = [r + [""] * (width - len(r)) for r in texts]
    raw = [list(r) + [None] * (width - len(r)) for r in grid]

    keep_cols = [c for c in range(width) if any(not SYMBOL_ONLY.match(r[c]) for r in texts)]
    keep_rows = [i for i, r in enumerate(texts) if any(r[c].strip() for c in keep_cols)]
    texts = [[texts[i][c] for c in keep_cols] for i in keep_rows]
    raw = [[raw[i][c] for c in keep_cols] for i in keep_rows]
    if len(keep_cols) < 2 or len(texts) < 2:
        return None

    first_data = next(
        (
            i
            for i, row in enumerate(texts)
            if row[0].strip()
            and parse_number(raw[i][0]) is None
            and any(parse_number(v) is not None for v in raw[i][1:])
        ),
        None,
    )
    if first_data is None:
        return _text_table(texts, title)
    return _numeric_table(texts, raw, first_data, title)


def _numeric_table(texts, raw, first_data: int, title: str) -> TableModel:
    n_data = len(texts[0]) - 1
    header_rows, notes, body_start = [], [], first_data
    for i, row in enumerate(texts[:first_data]):
        filled = [v for v in row[1:] if v.strip()]
        if len(filled) >= 2 or (filled and len(filled) >= 0.5 * n_data):
            header_rows.append(_fill_right(row[1:]) if len(filled) >= 2 else row[1:])
            body_start = i + 1
    # Rows above the headers are titles and notes; label-only rows between the headers and
    # the first value (e.g. "Revenue:") are row groups and belong to the body.
    for i, row in enumerate(texts[:first_data]):
        filled = [v for v in row[1:] if v.strip()]
        if i >= body_start and header_rows:
            break
        if row[0].strip():
            notes.append(_clean(row[0]))
        elif len(filled) == 1 and not header_rows:
            notes.append(_clean(filled[0]))
    if not header_rows:
        body_start = first_data
    columns = []
    for c in range(n_data):
        parts = [_clean(h[c]) for h in header_rows if h[c].strip()]
        columns.append(" ".join(parts) or f"Column {c + 1}")
    if not title and notes:
        title = notes[0]

    rows, groups = [], []  # groups: stack of (indent, label)
    for i in range(body_start, len(texts)):
        label_raw = texts[i][0]
        indent = len(label_raw) - len(label_raw.lstrip())
        label = _clean(label_raw).rstrip(":").strip()
        numbers = [parse_number(v) for v in raw[i][1:]]
        values = [_clean(v) for v in texts[i][1:]]
        while groups and groups[-1][0] >= indent:
            groups.pop()
        if label and not any(values):
            groups.append((indent, label))
            continue
        path = " > ".join([g for _, g in groups] + [label or f"Row {i + 1}"])
        rows.append(TableRow(path, values, numbers))
    # Header text can stretch over a column that holds no values; drop such columns.
    used = [c for c in range(n_data) if any(row.values[c] for row in rows)]
    columns = [columns[c] for c in used]
    for row in rows:
        row.values = [row.values[c] for c in used]
        row.numbers = [row.numbers[c] for c in used]
    return TableModel("numeric", title, notes, columns, rows)


def _text_table(texts, title: str) -> TableModel:
    header = [_clean(h) or f"Column {c + 1}" for c, h in enumerate(texts[0])]
    rows, last_label = [], ""
    for row in texts[1:]:
        values = [_clean(v) for v in row]
        # Cells spanning several rows (merged or left blank in PDFs) inherit the label above.
        last_label = values[0] or last_label
        values[0] = last_label
        rows.append(TableRow(last_label, values, [None] * len(values)))
    return TableModel("text", title, [], header, rows)


def _clean(text: str) -> str:
    return " ".join(text.split())


def _fill_right(row: list[str]) -> list[str]:
    out, last = [], ""
    for value in row:
        last = value if value.strip() else last
        out.append(last)
    return out


def row_lines(model: TableModel) -> list[str]:
    """One text line per row, used to build searchable table chunks."""
    lines = []
    for row in model.rows:
        if model.kind == "numeric":
            pairs = [f"{c} = {v}" for c, v in zip(model.columns, row.values, strict=True) if v]
            lines.append(f"{row.label}: " + "; ".join(pairs))
        else:
            pairs = [f"{c}: {v}" for c, v in zip(model.columns, row.values, strict=True) if v]
            lines.append("; ".join(pairs))
    return lines
