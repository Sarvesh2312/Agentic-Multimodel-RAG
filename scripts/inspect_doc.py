"""Write a readable dump of how a document was parsed, for checking by hand.

Run from the project root: uv run python -m scripts.inspect_doc "<document name>" [version]
Writes data/review/<document name> v<n>.md
"""

import re
import sys
from pathlib import Path

from sqlalchemy import select

from app.config import get_settings
from app.db.database import Database
from app.db.models import Chunk, Document, ImageRecord, TableCell, TableRecord


def main() -> None:
    name = sys.argv[1]
    db = Database(get_settings().database_url)
    with db.session() as session:
        document = session.scalar(select(Document).where(Document.name == name))
        if document is None:
            names = session.scalars(select(Document.name)).all()
            sys.exit(f"No document named {name!r}. Known: {names}")
        number = int(sys.argv[2]) if len(sys.argv) > 2 else None
        version = next(
            v
            for v in reversed(document.versions)
            if (number is None and v.is_current) or v.number == number
        )
        out = [f"# {document.name} v{version.number} ({version.filename})", ""]
        out.append(f"status {version.status}, pages {version.page_count}, date {version.doc_date}")
        out += [f"- warning: {w}" for w in version.warnings or []]

        out += ["", "## Section outline", ""]
        last = None
        for chunk in session.scalars(
            select(Chunk).where(Chunk.version_id == version.id).order_by(Chunk.ordinal)
        ):
            if chunk.section != last:
                depth = max(len(chunk.section) - 1, 0)
                out.append(
                    f"{'  ' * depth}- {chunk.section[-1] if chunk.section else '(no section)'}"
                    f" (p. {chunk.page_start})"
                )
                last = chunk.section

        out += ["", "## Tables", ""]
        for table in session.scalars(
            select(TableRecord)
            .where(TableRecord.version_id == version.id)
            .order_by(TableRecord.ordinal)
        ):
            out.append(
                f"### {table.ordinal}. {table.title} ({table.kind}, {table.row_count} rows, "
                f"p. {table.page_start}-{table.page_end})"
            )
            out.append(
                f"notes: {table.notes}  \ncolumns: {table.columns}  \n"
                f"section: {' > '.join(table.section)}"
            )
            cells = session.scalars(
                select(TableCell).where(TableCell.table_id == table.id, TableCell.row_index < 4)
            ).all()
            for cell in cells[:12]:
                out.append(
                    f"- `{cell.row_label}` | `{cell.column_label}` = {cell.value_text}"
                    f" ({cell.value_num})"
                )
            out.append("")

        out += ["## Images", ""]
        for image in session.scalars(
            select(ImageRecord)
            .where(ImageRecord.version_id == version.id)
            .order_by(ImageRecord.ordinal)
        ):
            out.append(
                f"- p. {image.page} {image.width}x{image.height} {image.status} {image.kind or ''}"
                f" hint={image.caption_hint!r}  \n  {image.caption or ''}"
            )

        out += ["", "## Chunks", ""]
        for chunk in session.scalars(
            select(Chunk).where(Chunk.version_id == version.id).order_by(Chunk.ordinal)
        ):
            out.append(f"### #{chunk.ordinal} {chunk.kind} p. {chunk.page_start}-{chunk.page_end}")
            out.append(f"_{chunk.context}_\n")
            out.append(chunk.text)
            out.append("")

    path = Path("data/review") / (
        re.sub(r"[^\w .-]", "_", f"{document.name} v{version.number}") + ".md"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
