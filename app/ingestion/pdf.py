"""PDF parsing with PyMuPDF: headings, paragraphs, tables, raster and vector figures.

Headings come from the PDF outline when it has one, otherwise from font size. Running
headers and footers are removed. Pages with almost no text but a large image are marked
as scans, so the vision model can transcribe them.
"""

import re
from collections import Counter
from dataclasses import dataclass

import pymupdf

from app.ingestion.blocks import Block, Heading, ImageBlock, Paragraph, ParsedDocument, TableBlock

BAND = 0.1  # top and bottom share of the page treated as header/footer area
MIN_IMAGE_SIDE = 60  # wide, short diagrams exist; icons are smaller than this
MIN_IMAGE_LONG_SIDE = 200
MAX_ASPECT = 8
FIGURE_RE = re.compile(r"^(figure|fig\.)\s*\d+\s*[:.]", re.IGNORECASE)  # a caption, not prose
TOC_LEADER = re.compile(r"\.{5,}\s*\d+\s*$")
NUMBERING = re.compile(r"^\d+(\.\d+)*\.?$")
BULLETS = ("•", "▪", "◦", "–", "- ", "* ")
BOLD = 16


@dataclass
class Line:
    text: str
    size: float
    bold: bool
    rect: pymupdf.Rect


def parse_pdf(data: bytes) -> ParsedDocument:
    doc = pymupdf.open(stream=data, filetype="pdf")
    pages_lines = [_page_lines(page) for page in doc]
    boilerplate = _boilerplate(doc, pages_lines)
    body_size = _body_size(pages_lines)
    toc = _toc_by_page(doc)
    blocks: list[Block] = []
    warnings: list[str] = []
    seen_images: Counter[int] = Counter(
        info["xref"] for page in doc for info in page.get_image_info(xrefs=True)
    )

    for page, lines in zip(doc, pages_lines, strict=True):
        n = page.number + 1
        items: list[tuple[float, float, Block]] = []
        try:
            tables = page.find_tables().tables
        except Exception as exc:  # PyMuPDF table detection can fail on odd pages
            tables = []
            warnings.append(f"page {n}: table detection failed ({type(exc).__name__})")
        table_rects = [pymupdf.Rect(t.bbox) for t in tables]
        for table, rect in zip(tables, table_rects, strict=True):
            items.append((rect.y0, rect.x0, TableBlock(table.extract(), n, n)))

        page_toc = toc.get(page.number, [])
        for level, title in page_toc:
            items.append((_locate(page, title) - 0.5, 0, Heading(title, level, n)))
        toc_texts = [_norm(t) for _, t in page_toc]

        kept = [
            line
            for line in lines
            if _norm_key(line.text) not in boilerplate
            and not TOC_LEADER.search(line.text)
            and not any(_inside(line.rect, r) for r in table_rects)
            and not (toc_texts and _is_toc_heading_line(line, toc_texts, body_size))
        ]
        for y, x, block in _paragraphs(kept, n, body_size, use_fonts=not toc):
            items.append((y, x, block))

        figure_lines = [line for line in lines if FIGURE_RE.match(line.text)]
        images, covered = _raster_images(doc, page, seen_images, figure_lines)
        items.extend(images)
        items.extend(_vector_figures(page, figure_lines, table_rects, covered))

        text_chars = sum(len(line.text) for line in lines)
        if text_chars < 30 and _image_coverage(page) > 0.5:
            pix = page.get_pixmap(dpi=150)
            scan = ImageBlock(pix.tobytes("png"), "png", pix.width, pix.height, n, None, True)
            items.append((0, 0, scan))

        items.sort(key=lambda item: (item[0], item[1]))
        blocks.extend(block for _, _, block in items)

    return ParsedDocument(blocks, doc.page_count, warnings)


def _page_lines(page: pymupdf.Page) -> list[Line]:
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = " ".join("".join(s["text"] for s in line["spans"]).split())
            size = max(s["size"] for s in spans)
            bold = all(s["flags"] & BOLD or "bold" in s["font"].lower() for s in spans)
            rect = pymupdf.Rect(line["bbox"])
            previous = lines[-1] if lines else None
            # A heading number and its title are often separate lines on one baseline.
            if (
                previous
                and abs(previous.rect.y1 - rect.y1) < 2
                and 0 <= rect.x0 - previous.rect.x1 < 40
            ):
                lines[-1] = Line(
                    f"{previous.text} {text}",
                    max(previous.size, size),
                    previous.bold and bold,
                    previous.rect | rect,
                )
                continue
            lines.append(Line(text, size, bold, rect))
    return lines


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _norm_key(text: str) -> str:
    return re.sub(r"\d+", "#", _norm(text))


def _boilerplate(doc: pymupdf.Document, pages_lines: list[list[Line]]) -> set[str]:
    """Lines repeated across many pages, such as running headers, footers and page numbers."""
    if doc.page_count < 3:
        return set()
    band_counts: Counter[str] = Counter()
    any_counts: Counter[str] = Counter()
    for page, lines in zip(doc, pages_lines, strict=True):
        height = page.rect.height
        band = {
            _norm_key(x.text)
            for x in lines
            if x.rect.y1 < height * BAND or x.rect.y0 > height * (1 - BAND)
        }
        band_counts.update(band)
        any_counts.update({_norm_key(x.text) for x in lines})
    pages = doc.page_count
    repeated = {k for k, c in band_counts.items() if c >= max(3, 0.3 * pages)}
    repeated |= {k for k, c in any_counts.items() if c >= 0.5 * pages and len(k) > 3}
    return repeated


def _body_size(pages_lines: list[list[Line]]) -> float:
    sizes: Counter[float] = Counter()
    for lines in pages_lines:
        for line in lines:
            sizes[round(line.size, 1)] += len(line.text)
    return sizes.most_common(1)[0][0] if sizes else 11.0


def _toc_by_page(doc: pymupdf.Document) -> dict[int, list[tuple[int, str]]]:
    toc: dict[int, list[tuple[int, str]]] = {}
    for level, title, page in doc.get_toc(simple=True):
        title = " ".join(title.split())
        # Skip entries pointing at the cover, such as the document's own title.
        if page >= 2 and title:
            toc.setdefault(page - 1, []).append((level, title))
    return toc


def _locate(page: pymupdf.Page, title: str) -> float:
    words = re.sub(r"^[\d.]+\s*", "", title)
    for needle in (title, words, words[:40]):
        if needle and (hits := page.search_for(needle)):
            return hits[0].y0
    return 0.0


def _is_toc_heading_line(line: Line, toc_texts: list[str], body_size: float) -> bool:
    """True for a line that only repeats an outline heading (its title or its number)."""
    if not (line.bold or line.size > body_size + 0.5):
        return False
    text = _norm(line.text)
    return any(text and text in title and len(text) >= 0.3 * len(title) for title in toc_texts) or (
        bool(NUMBERING.match(text)) and any(title.startswith(text) for title in toc_texts)
    )


def _heading_level(line: Line, body_size: float) -> int | None:
    if len(line.text) > 120 or not re.search(r"[A-Za-z]", line.text):
        return None
    if line.size >= body_size * 1.15 and (line.bold or line.size >= body_size * 1.4):
        return 1
    if line.bold and re.match(r"^\d+(\.\d+)+\.?\s+\S", line.text):
        return 2
    return None


def _paragraphs(lines: list[Line], page: int, body_size: float, use_fonts: bool):
    """Group lines into paragraphs by vertical gaps; emit font-based headings when asked."""
    out, current, start, last = [], [], None, None

    def flush():
        nonlocal current, start
        if current:
            out.append((start.y0, start.x0, Paragraph(_join(current), page)))
        current, start = [], None

    for line in lines:
        level = _heading_level(line, body_size) if use_fonts else None
        if level:
            flush()
            out.append((line.rect.y0, line.rect.x0, Heading(line.text, level, page)))
            last = line
            continue
        gap = line.rect.y0 - last.rect.y1 if last else 0
        new_paragraph = (
            last is None
            or gap > max(4.0, 0.6 * line.size)
            or line.text.startswith(BULLETS)
            or line.rect.y0 < last.rect.y0 - 2  # moved up: next column
        )
        if new_paragraph:
            flush()
        if start is None:
            start = line.rect
        current.append(line.text)
        last = line
    flush()
    return out


def _join(lines: list[str]) -> str:
    text = ""
    for line in lines:
        if text.endswith("-") and line[:1].islower():
            text = text[:-1] + line  # re-join a hyphenated word
        else:
            text = f"{text} {line}" if text else line
    return text


def _inside(rect: pymupdf.Rect, container: pymupdf.Rect) -> bool:
    overlap = rect & container
    return not overlap.is_empty and overlap.get_area() >= 0.6 * max(rect.get_area(), 1e-6)


def _caption_near(rect: pymupdf.Rect, figure_lines: list[Line]) -> str | None:
    best = None
    for line in figure_lines:
        distance = min(abs(line.rect.y0 - rect.y1), abs(rect.y0 - line.rect.y1))
        if distance < 80 and (best is None or distance < best[0]):
            best = (distance, line.text)
    return best[1] if best else None


def _raster_images(doc, page, seen_images: Counter, figure_lines):
    items, covered = [], []
    pages = doc.page_count
    for info in page.get_image_info(xrefs=True):
        xref, rect = info["xref"], pymupdf.Rect(info["bbox"])
        if not xref or (pages >= 5 and seen_images[xref] >= 3):  # logos and page decorations
            continue
        width, height = info["width"], info["height"]
        if (
            min(width, height) < MIN_IMAGE_SIDE
            or max(width, height) < MIN_IMAGE_LONG_SIDE
            or max(width, height) / min(width, height) > MAX_ASPECT
        ):
            continue
        extracted = doc.extract_image(xref)
        if not extracted:
            continue
        covered.append(rect)
        block = ImageBlock(
            extracted["image"],
            extracted["ext"],
            width,
            height,
            page.number + 1,
            _caption_near(rect, figure_lines),
        )
        items.append((rect.y0, rect.x0, block))
    return items, covered


def _vector_figures(page, figure_lines, table_rects, covered):
    """Render drawn (vector) figures that have a "Figure N" caption and no raster image."""
    if not figure_lines:
        return []
    try:
        clusters = page.cluster_drawings()
    except Exception:
        return []
    page_area = page.rect.get_area()
    items = []
    for rect in clusters:
        rect = pymupdf.Rect(rect)
        if rect.get_area() < 0.05 * page_area or rect.width < MIN_IMAGE_LONG_SIDE:
            continue
        if any(_inside(rect, t) or _inside(t, rect) for t in table_rects):
            continue
        if any(not (rect & c).is_empty for c in covered):
            continue
        caption = _caption_near(rect, figure_lines)
        if not caption:
            continue
        pix = page.get_pixmap(dpi=120, clip=rect)
        block = ImageBlock(
            pix.tobytes("png"), "png", pix.width, pix.height, page.number + 1, caption
        )
        items.append((rect.y0, rect.x0, block))
    return items


def _image_coverage(page: pymupdf.Page) -> float:
    area = page.rect.get_area()
    return max(
        (pymupdf.Rect(i["bbox"]).get_area() / area for i in page.get_image_info()), default=0
    )
