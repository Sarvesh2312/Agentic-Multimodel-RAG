"""Word and Excel parsing."""

import io
import re
from datetime import date

import docx
import openpyxl
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph as DocxParagraph
from openpyxl.utils import get_column_letter
from PIL import Image

from app.ingestion.blocks import (  # noqa: F401  BadDocument is re-exported
    BadDocument,
    Block,
    Heading,
    ImageBlock,
    Paragraph,
    ParsedDocument,
    TableBlock,
)

HEADING_STYLE = re.compile(r"^heading\s*(\d)$", re.IGNORECASE)
MIN_IMAGE_SIDE = 60
MIN_IMAGE_LONG_SIDE = 200


def parse_docx(data: bytes) -> ParsedDocument:
    doc = docx.Document(io.BytesIO(data))
    blocks: list[Block] = []
    warnings: list[str] = []
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = DocxParagraph(child, doc)
            blocks.extend(_docx_images(doc, child, warnings))
            text = " ".join(paragraph.text.replace("\xa0", " ").split())
            if not text:
                continue
            level = _docx_heading_level(paragraph, text)
            blocks.append(Heading(text, level) if level else Paragraph(text))
        elif child.tag == qn("w:tbl"):
            blocks.extend(_docx_table(Table(child, doc)))
    return ParsedDocument(blocks, None, warnings)


def _docx_heading_level(paragraph: DocxParagraph, text: str) -> int | None:
    style = paragraph.style.name if paragraph.style is not None else ""
    if match := HEADING_STYLE.match(style):
        return int(match.group(1))
    if style.lower() == "title":
        return 1
    # Many exported reports use no heading styles: headings are short, fully bold lines.
    if len(text) > 120 or text.endswith((".", ":", ",")) or not re.search(r"[A-Za-z]", text):
        return None
    runs = [r for r in paragraph.runs if r.text.strip()]
    style_bold = bool(paragraph.style is not None and paragraph.style.font.bold)
    if runs and all(r.bold or (r.bold is None and style_bold) for r in runs):
        letters = re.sub(r"[^A-Za-z]", "", text)
        if letters.isupper() and len(letters) > 1:
            return 1
        style_italic = bool(paragraph.style is not None and paragraph.style.font.italic)
        if all(r.italic or (r.italic is None and style_italic) for r in runs):
            return 3
        return 2
    return None


def _docx_table(table: Table) -> list[Block]:
    grid = []
    for row in table.rows:
        cells, seen = [], set()
        for cell in row.cells:
            if id(cell._tc) in seen:  # a merged cell is returned once per grid column
                continue
            seen.add(id(cell._tc))
            cells.append(" ".join(cell.text.replace("\xa0", " ").split()))
        grid.append(cells)
    width = max((len(r) for r in grid), default=0)
    if width <= 1:
        # Single-column tables are layout boxes around ordinary text.
        return [Paragraph(r[0]) for r in grid if r and r[0]]
    return [TableBlock(grid)]


def _docx_images(doc: DocxDocument, element, warnings: list[str]) -> list[Block]:
    blocks = []
    for rid in element.xpath(".//a:blip/@r:embed"):
        part = doc.part.related_parts.get(rid)
        if part is None:
            continue
        data = part.blob
        try:
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
                extension = (image.format or "png").lower()
        except Exception:
            warnings.append(f"unreadable image {part.partname}")
            continue
        if min(width, height) >= MIN_IMAGE_SIDE and max(width, height) >= MIN_IMAGE_LONG_SIDE:
            blocks.append(ImageBlock(data, extension, width, height))
    return blocks


def parse_xlsx(data: bytes) -> ParsedDocument:
    workbook = openpyxl.load_workbook(io.BytesIO(data), data_only=True)
    blocks: list[Block] = []
    warnings: list[str] = []
    for sheet in workbook.worksheets:
        if sheet.sheet_state != "visible":
            continue
        hidden_cols = {k for k, d in sheet.column_dimensions.items() if d.hidden}
        grid = []
        for row in sheet.iter_rows():
            if sheet.row_dimensions[row[0].row].hidden:
                continue
            values = []
            for cell in row:
                if get_column_letter(cell.column) in hidden_cols:
                    continue
                value = cell.value
                if isinstance(value, str) and cell.alignment and cell.alignment.indent:
                    value = "  " * int(cell.alignment.indent) + value
                if isinstance(value, date):
                    value = value.isoformat()
                values.append(value)
            grid.append(values)
        if not any(v is not None for row in grid for v in row):
            continue
        blocks.append(Heading(sheet.title, 1))
        blocks.append(TableBlock(grid, title=sheet.title))
    return ParsedDocument(blocks, None, warnings)


PARSERS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".xlsx": "xlsx",
    ".pptx": "pptx",
    ".html": "html",
    ".htm": "html",
}


def parse_file(data: bytes, filename: str) -> ParsedDocument:
    import zipfile

    import pymupdf

    from app.ingestion.pdf import parse_pdf
    from app.ingestion.slides import parse_pptx
    from app.ingestion.web import parse_html

    suffix = filename[filename.rfind(".") :].lower() if "." in filename else ""
    kind = PARSERS.get(suffix)
    parser = {
        "pdf": parse_pdf,
        "docx": parse_docx,
        "xlsx": parse_xlsx,
        "pptx": parse_pptx,
        "html": parse_html,
    }.get(kind)
    if parser is None:
        raise ValueError(f"unsupported file type: {suffix or filename}")
    try:
        return parser(data)
    except (pymupdf.FileDataError, zipfile.BadZipFile, KeyError) as exc:
        raise BadDocument(f"the file is damaged or not a real {kind.upper()} file") from exc
