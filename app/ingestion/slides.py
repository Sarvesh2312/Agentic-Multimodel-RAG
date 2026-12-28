"""PowerPoint (.pptx) parsing, read directly with python-pptx (no LibreOffice needed).

Each slide becomes a section headed by its title; "page" is the slide number, so citations
point at slides. Shapes are read top to bottom, then left to right, the way people read a
slide. Charts are read from the data stored inside the file, so their numbers are exact
rather than guessed from a picture. Speaker notes are kept, marked as notes.
"""

import io

from PIL import Image, UnidentifiedImageError
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE, PP_PLACEHOLDER
from pptx.exc import PackageNotFoundError

from app.ingestion.blocks import (
    BadDocument,
    Block,
    Heading,
    ImageBlock,
    Paragraph,
    ParsedDocument,
    TableBlock,
)

MIN_IMAGE_SIDE = 60
MIN_IMAGE_LONG_SIDE = 200
TITLES = {PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE}
SKIPPED = {PP_PLACEHOLDER.SLIDE_NUMBER, PP_PLACEHOLDER.FOOTER, PP_PLACEHOLDER.DATE}


def parse_pptx(data: bytes) -> ParsedDocument:
    try:
        deck = Presentation(io.BytesIO(data))
    except PackageNotFoundError as exc:
        raise BadDocument("the file is damaged or not a real PPTX file") from exc
    blocks: list[Block] = []
    warnings: list[str] = []
    for number, slide in enumerate(deck.slides, 1):
        title = _title(slide)
        blocks.append(
            Heading(f"Slide {number}: {title}" if title else f"Slide {number}", 1, number)
        )
        for shape in _reading_order(slide.shapes):
            _shape(shape, number, blocks, warnings, title)
        if slide.has_notes_slide:
            notes = _clean(slide.notes_slide.notes_text_frame.text)
            if notes:
                blocks.append(Paragraph(f"Speaker notes: {notes}", number))
    return ParsedDocument(blocks, len(deck.slides), warnings)


def _title(slide) -> str:
    for shape in slide.placeholders:
        if shape.placeholder_format.type in TITLES and shape.has_text_frame:
            return _clean(shape.text_frame.text)
    return ""


def _reading_order(shapes) -> list:
    return sorted(shapes, key=lambda s: ((s.top or 0) // 100_000, s.left or 0))  # ~0.1 inch rows


def _shape(shape, page: int, blocks: list[Block], warnings: list[str], title: str) -> None:
    if shape.is_placeholder:
        kind = shape.placeholder_format.type
        if kind in SKIPPED or (kind in TITLES and _clean(shape.text_frame.text) == title):
            return
    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for child in _reading_order(shape.shapes):
            _shape(child, page, blocks, warnings, title)
    elif getattr(shape, "has_chart", False):
        _chart(shape.chart, page, blocks)
    elif getattr(shape, "has_table", False):
        grid = [[_clean(cell.text) or None for cell in row.cells] for row in shape.table.rows]
        if grid:
            blocks.append(TableBlock(grid, page))
    elif shape.shape_type == MSO_SHAPE_TYPE.PICTURE or _has_picture(shape):
        _picture(shape, page, blocks, warnings)
    elif getattr(shape, "has_text_frame", False):
        for paragraph in shape.text_frame.paragraphs:
            text = _clean("".join(run.text for run in paragraph.runs) or paragraph.text)
            if text:
                bullet = "  " * paragraph.level + "- " if paragraph.level else ""
                blocks.append(Paragraph(f"{bullet}{text}", page))


def _has_picture(shape) -> bool:
    try:
        return shape.image is not None
    except (AttributeError, ValueError):
        return False


def _picture(shape, page: int, blocks: list[Block], warnings: list[str]) -> None:
    try:
        data = shape.image.blob
        with Image.open(io.BytesIO(data)) as picture:
            width, height = picture.size
            extension = (picture.format or shape.image.ext).lower().replace("jpeg", "jpg")
    except (UnidentifiedImageError, OSError, ValueError, AttributeError):
        warnings.append(f"slide {page}: skipped a picture that could not be read")
        return
    if min(width, height) < MIN_IMAGE_SIDE or max(width, height) < MIN_IMAGE_LONG_SIDE:
        return  # logos, icons and bullets
    alt = shape._element.xpath("./p:nvPicPr/p:cNvPr/@descr")
    hint = _clean(alt[0]) if alt else ""
    blocks.append(ImageBlock(data, extension, width, height, page, caption_hint=hint or None))


def _chart(chart, page: int, blocks: list[Block]) -> None:
    """The chart's own data as a table: categories down, one column per series."""
    title = _clean(chart.chart_title.text_frame.text) if chart.has_title else ""
    try:
        plot = chart.plots[0]
        categories = [str(c) for c in plot.categories]
        series = [
            (s.name or f"Series {n}", list(s.values))
            for n, s in enumerate((s for p in chart.plots for s in p.series), 1)
        ]
    except (IndexError, KeyError, ValueError):
        return
    if not series:
        return
    if not categories:
        categories = [str(i + 1) for i in range(max(len(v) for _, v in series))]
    grid: list[list] = [["Category", *[name for name, _ in series]]]
    for row, category in enumerate(categories):
        grid.append([category, *[v[row] if row < len(v) else None for _, v in series]])
    label = f"Chart: {title}" if title else "Chart"
    blocks.append(Paragraph(f"{label} ({_chart_type(chart)}).", page))
    blocks.append(TableBlock(grid, page, title=label))


def _chart_type(chart) -> str:
    name = str(chart.chart_type).split(".")[-1].split(" ")[0]
    return name.replace("_", " ").lower() + " chart"


def _clean(text: str | None) -> str:
    return " ".join((text or "").replace("\x0b", " ").replace("\xa0", " ").split())
