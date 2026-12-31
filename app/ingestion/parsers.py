"""Picks the parser for a file by its extension (a registry of Factory functions).

Every parser turns its format into the same format-independent blocks
(app/ingestion/blocks.py), so the rest of the pipeline never looks at the file type.
To support a new format, write `parse_<kind>(data) -> ParsedDocument` and add it here.
"""

import zipfile
from collections.abc import Callable

import pymupdf

from app.ingestion.blocks import BadDocument, ParsedDocument
from app.ingestion.office import parse_docx, parse_xlsx
from app.ingestion.pdf import parse_pdf
from app.ingestion.slides import parse_pptx
from app.ingestion.web import parse_html

# File extension -> kind of document.
PARSERS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".xlsx": "xlsx",
    ".pptx": "pptx",
    ".html": "html",
    ".htm": "html",
}
PARSER_FOR_KIND: dict[str, Callable[[bytes], ParsedDocument]] = {
    "pdf": parse_pdf,
    "docx": parse_docx,
    "xlsx": parse_xlsx,
    "pptx": parse_pptx,
    "html": parse_html,
}
# What a damaged file raises inside the parsing libraries.
DAMAGED_FILE_ERRORS = (pymupdf.FileDataError, zipfile.BadZipFile, KeyError)


def suffix_of(filename: str) -> str:
    return filename[filename.rfind(".") :].lower() if "." in filename else ""


def parse_file(data: bytes, filename: str) -> ParsedDocument:
    suffix = suffix_of(filename)
    kind = PARSERS.get(suffix)
    if kind is None:
        raise ValueError(f"unsupported file type: {suffix or filename}")
    try:
        return PARSER_FOR_KIND[kind](data)
    except DAMAGED_FILE_ERRORS as exc:
        raise BadDocument(f"the file is damaged or not a real {kind.upper()} file") from exc
