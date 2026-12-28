"""Web page (HTML) parsing: the main content as headings, paragraphs, tables and images.

Navigation, headers, footers, scripts and forms are dropped. When the page marks its content
with <article> or <main>, only that part is read. Images are read only from data: URIs: a
page fetched from the web has its images downloaded and inlined at fetch time (see
app/ingestion/fetch.py), so parsing never goes online and each version is a full snapshot.
"""

import base64
import binascii
import hashlib
import io
import re
from dataclasses import dataclass

import lxml.html
from lxml import etree
from PIL import Image, UnidentifiedImageError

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
MAX_TABLE_SPAN = 50

# Removed with everything inside them.
DROP_TAGS = {
    "script", "style", "noscript", "template", "svg", "canvas", "iframe", "object", "embed",
    "nav", "header", "footer", "aside", "form", "button", "select", "input", "textarea",
    "dialog", "menu",
}  # fmt: skip
DROP_ROLES = {"navigation", "banner", "contentinfo", "complementary", "search", "dialog"}
# Cookie banners, share bars and the like, matched on class or id words.
DROP_HINT = re.compile(
    r"(^|[\s_-])(cookie|consent|share|social|newsletter|subscribe|breadcrumbs?|sidebar|"
    r"related|comments?|advert|ads|popup|modal|toc|table-of-contents)([\s_-]|$)",
    re.IGNORECASE,
)
HEADING = {f"h{n}": n for n in range(1, 7)}
TEXT_BLOCKS = {"p", "blockquote", "pre", "dt", "dd", "figcaption", "caption", "address"}
CONTAINERS = {"ul", "ol", "dl"}
DATA_URI = re.compile(r"^data:image/([a-z0-9.+-]+);base64,(.*)$", re.IGNORECASE | re.DOTALL)


@dataclass
class PageInfo:
    title: str | None
    date: str | None  # YYYY-MM-DD from the page's metadata, when it states one


def parse_html(data: bytes) -> ParsedDocument:
    root = _content_root(_document(data))
    blocks: list[Block] = []
    warnings: list[str] = []
    title = page_info(data).title
    if title and not root.xpath(".//h1"):
        blocks.append(Heading(title, 1))
    _walk(root, blocks, warnings)
    if not any(isinstance(b, Paragraph | TableBlock) for b in blocks):
        warnings.append("no readable text found on the page")
    return ParsedDocument(blocks, None, warnings)


def page_info(data: bytes) -> PageInfo:
    doc = _document(data, clean=False)

    def meta(*names: str) -> str | None:
        for name in names:
            for node in doc.xpath(f'//meta[@property="{name}" or @name="{name}"]/@content'):
                if node.strip():
                    return node.strip()
        return None

    title = meta("og:title", "twitter:title") or _text(doc.find(".//title")) or None
    stamp = meta("article:modified_time", "article:published_time", "date", "dc.date")
    if stamp is None:
        times = doc.xpath("//time/@datetime")
        stamp = times[0] if times else None
    match = re.match(r"\d{4}-\d{2}-\d{2}", stamp or "")
    return PageInfo(title[:300] if title else None, match.group(0) if match else None)


def content_digest(data: bytes) -> str:
    """SHA-256 of what the parser extracts, so ads, tracking code and timestamps that change
    on every load do not make a new version."""
    digest = hashlib.sha256()
    for block in parse_html(data).blocks:
        if isinstance(block, ImageBlock):
            digest.update(b"I" + hashlib.sha256(block.data).digest())
        elif isinstance(block, TableBlock):
            digest.update(b"T" + repr(block.grid).encode())
        else:
            digest.update(type(block).__name__[0].encode() + block.text.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def content_root(data: bytes):
    """The element the parser reads, after cleaning; used to find the images worth fetching."""
    return _content_root(_document(data))


# Internals -----------------------------------------------------------------------------------


def decode(data: bytes, declared: str | None = None) -> str:
    """Page bytes as text: the charset the server or page declares, else UTF-8, else
    Windows-1252 (which accepts any byte)."""
    head = data[:4096].decode("ascii", "ignore")
    match = re.search(r"""<meta[^>]+charset=["']?([\w.:-]+)""", head, re.IGNORECASE)
    for charset in (declared, match.group(1) if match else None, "utf-8"):
        if not charset:
            continue
        try:
            return data.decode(charset).removeprefix("\ufeff")
        except (LookupError, UnicodeDecodeError):
            continue
    return data.decode("cp1252", "replace")


def _document(data: bytes, *, clean: bool = True):
    text = re.sub(r"^\s*<\?xml[^>]*\?>", "", decode(data))  # lxml refuses str with one
    try:
        doc = lxml.html.document_fromstring(text)
    except (etree.ParserError, ValueError) as exc:
        raise BadDocument("the file is not a readable HTML page") from exc
    if clean:
        for element in list(doc.iter()):
            if element.getparent() is not None and _is_noise(element):
                element.drop_tree()
    return doc


def _is_noise(element) -> bool:
    if not isinstance(element.tag, str):  # comments and processing instructions
        return True
    if element.tag in DROP_TAGS or element.get("hidden") is not None:
        return True
    if element.get("aria-hidden") == "true" or element.get("role") in DROP_ROLES:
        return True
    style = (element.get("style") or "").replace(" ", "").lower()
    if "display:none" in style or "visibility:hidden" in style:
        return True
    if element.tag in {"div", "section", "span", "ul", "ol"}:
        if DROP_HINT.search(f"{element.get('class', '')} {element.get('id', '')}"):
            return True
    return element.tag in {"ul", "ol"} and _is_contents_list(element)


def _is_contents_list(element) -> bool:
    """A list that only links to places on the same page ("On this page")."""
    links = element.xpath(".//a[@href]")
    if len(links) < 3 or not all(a.get("href", "").startswith("#") for a in links):
        return False
    linked = sum(len(_text(a)) for a in links)
    return linked >= 0.8 * len(_text(element))


def _content_root(doc):
    for path in ("//article", "//main", "//*[@role='main']"):
        found = doc.xpath(path)
        if len(found) == 1 and len(_text(found[0])) > 200:
            return found[0]
    body = doc.find("body")
    return body if body is not None else doc


def _walk(element, blocks: list[Block], warnings: list[str]) -> None:
    loose = [element.text or ""]  # text sitting directly in a container (div, section, ...)
    for child in element:
        tag = child.tag if isinstance(child.tag, str) else ""
        if tag in HEADING:
            _flush(loose, blocks)
            if text := _text(child):
                blocks.append(Heading(text, HEADING[tag]))
        elif tag in TEXT_BLOCKS:
            _flush(loose, blocks)
            for image in child.iter("img"):
                _image(image, blocks, warnings)
            if text := _text(child):
                blocks.append(Paragraph(text))
        elif tag == "li":
            _flush(loose, blocks)
            nested = [c for c in child if c.tag in CONTAINERS | {"table"}]
            for item in nested:
                child.remove(item)  # read nested lists and tables as their own blocks
            if text := _text(child):
                blocks.append(Paragraph(f"- {text}"))
            for item in nested:
                _walk_one(item, blocks, warnings)
        elif tag == "table":
            _flush(loose, blocks)
            _table(child, blocks)
        elif tag == "img":
            _flush(loose, blocks)
            _image(child, blocks, warnings)
        elif tag == "br":
            pass
        elif tag in {"a", "span", "strong", "em", "b", "i", "code", "small", "mark", "sub",
                     "sup", "abbr", "cite", "q", "time", "u", "s", "label"}:  # fmt: skip
            for image in child.iter("img"):
                _image(image, blocks, warnings)
            loose.append(child.text_content())
        else:
            _flush(loose, blocks)
            _walk(child, blocks, warnings)
        loose.append(child.tail or "")
    _flush(loose, blocks)


def _walk_one(element, blocks: list[Block], warnings: list[str]) -> None:
    wrapper = lxml.html.Element("div")
    wrapper.append(element)
    _walk(wrapper, blocks, warnings)


def _flush(loose: list[str], blocks: list[Block]) -> None:
    text = " ".join(" ".join(loose).replace("\xa0", " ").split())
    loose.clear()
    if text:
        blocks.append(Paragraph(text))


def _text(element) -> str:
    if element is None:
        return ""
    return " ".join(element.text_content().replace("\xa0", " ").split())


def _table(table, blocks: list[Block]) -> None:
    caption = table.find("caption")
    title = _text(caption) or None
    grid: list[list[str | None]] = []
    pending: dict[int, tuple[int, str]] = {}  # column -> (rows left, value) for rowspan
    for row in table.xpath("./tr|./thead/tr|./tbody/tr|./tfoot/tr"):
        values: list[str | None] = []
        cells = iter(row.xpath("./th|./td"))
        col = 0
        while True:
            if col in pending:
                left, value = pending[col]
                values.append(value)
                pending[col] = (left - 1, value)
                if left - 1 <= 0:
                    del pending[col]
                col += 1
                continue
            cell = next(cells, None)
            if cell is None:
                break
            value = _text(cell) or None
            colspan = _span(cell.get("colspan"))
            rowspan = _span(cell.get("rowspan"))
            for offset in range(colspan):
                values.append(value)
                if rowspan > 1:
                    pending[col + offset] = (rowspan - 1, value)
            col += colspan
        if any(values):
            grid.append(values)
    if not grid:
        return
    width = max(len(r) for r in grid)
    grid = [r + [None] * (width - len(r)) for r in grid]
    if width == 1 or len(grid) == 1:  # a layout table, not data: read it as text
        for r in grid:
            if text := " ".join(v for v in r if v):
                blocks.append(Paragraph(text))
        return
    blocks.append(TableBlock(grid, title=title))


def _span(value: str | None) -> int:
    try:
        return max(1, min(int(value or 1), MAX_TABLE_SPAN))
    except ValueError:
        return 1


def _image(img, blocks: list[Block], warnings: list[str]) -> None:
    match = DATA_URI.match((img.get("src") or "").strip())
    if not match:
        return
    try:
        data = base64.b64decode(match.group(2), validate=False)
        with Image.open(io.BytesIO(data)) as picture:
            width, height = picture.size
            extension = (picture.format or match.group(1)).lower().replace("jpeg", "jpg")
    except (binascii.Error, UnidentifiedImageError, OSError, ValueError):
        warnings.append("skipped an image that could not be read")
        return
    if min(width, height) < MIN_IMAGE_SIDE or max(width, height) < MIN_IMAGE_LONG_SIDE:
        return  # icons, avatars and spacers
    alt = " ".join((img.get("alt") or img.get("title") or "").split()) or None
    blocks.append(ImageBlock(data, extension, width, height, caption_hint=alt))
