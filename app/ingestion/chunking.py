"""Section-aware chunking: chunks never cross a heading and carry their section path."""

import re
from dataclasses import dataclass, field

from app.ingestion.blocks import Block, Heading, ImageBlock, Paragraph, TableBlock
from app.ingestion.tables import TableModel, normalize_table, row_lines

MAX_TOKENS = 350  # bge-small reads 512 tokens; this leaves room for the context prefix
CONTEXT_BEFORE = 600  # characters of text before an image passed to the captioner
CONTEXT_AFTER = 400
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def estimate_tokens(text: str) -> int:
    return len(text) // 4 + 1


@dataclass
class ChunkDraft:
    kind: str  # text / table
    text: str
    section: list[str]
    page_start: int | None
    page_end: int | None
    table_index: int | None = None


@dataclass
class TableDraft:
    model: TableModel
    section: list[str]
    page_start: int | None
    page_end: int | None


@dataclass
class ImageDraft:
    block: ImageBlock
    section: list[str]
    context: str | None = None  # nearby text of the same section, for the caption prompt


@dataclass
class Assembled:
    chunks: list[ChunkDraft] = field(default_factory=list)
    tables: list[TableDraft] = field(default_factory=list)
    images: list[ImageDraft] = field(default_factory=list)


def assemble(blocks: list[Block], max_tokens: int = MAX_TOKENS) -> Assembled:
    out = Assembled()
    headings: list[tuple[int, str]] = []
    buffer: list[Paragraph] = []

    def section() -> list[str]:
        return [text for _, text in headings]

    def flush() -> None:
        if buffer:
            pages = [p.page for p in buffer if p.page is not None]
            text = "\n".join(p.text for p in buffer)
            out.chunks.append(
                ChunkDraft(
                    "text", text, section(), min(pages, default=None), max(pages, default=None)
                )
            )
            buffer.clear()

    merged = _merge_continued_tables(blocks)
    for position, block in enumerate(merged):
        if isinstance(block, Heading):
            flush()
            headings = [h for h in headings if h[0] < block.level] + [(block.level, block.text)]
        elif isinstance(block, Paragraph):
            for piece in _split_long(block, max_tokens):
                size = sum(estimate_tokens(p.text) for p in buffer)
                if buffer and size + estimate_tokens(piece.text) > max_tokens:
                    flush()
                buffer.append(piece)
        elif isinstance(block, TableBlock):
            model = normalize_table(block.grid, block.title or "")
            if model is None:
                for row in block.grid:
                    text = " ".join(str(v) for v in row if v not in (None, "")).strip()
                    if text:
                        buffer.append(Paragraph(text, block.page))
                continue
            # A short lead-in ("The components of debt were as follows:") belongs to the table.
            intro = None
            if buffer and buffer[-1].text.endswith(":") and len(buffer[-1].text) < 300:
                intro = buffer.pop().text
            flush()
            if not model.title and section():
                model.title = section()[-1]
            out.tables.append(TableDraft(model, section(), block.page, block.page_end))
            _table_chunks(out, model, len(out.tables) - 1, section(), block, max_tokens, intro)
        elif isinstance(block, ImageBlock):
            context = None if block.is_page_scan else image_context(merged, position)
            out.images.append(ImageDraft(block, section(), context))
    flush()
    return out


def image_context(
    blocks: list[Block], position: int, before: int = CONTEXT_BEFORE, after: int = CONTEXT_AFTER
) -> str | None:
    """The text around the image at blocks[position], within its section: what the document
    says about the figure, so the captioner can name what it shows."""

    def gather(indices, limit: int) -> list[str]:
        texts, size = [], 0
        for i in indices:
            block = blocks[i]
            if isinstance(block, Heading):
                break  # stay in the image's own section
            if isinstance(block, Paragraph):
                texts.append(block.text)
                size += len(block.text)
                if size >= limit:
                    break
        return texts

    earlier = " ".join(reversed(gather(range(position - 1, -1, -1), before)))
    later = " ".join(gather(range(position + 1, len(blocks)), after))
    earlier = ("..." + earlier[-before:].split(" ", 1)[-1]) if len(earlier) > before else earlier
    later = (later[:after].rsplit(" ", 1)[0] + "...") if len(later) > after else later
    parts = [f"Before the image: {earlier}" if earlier else "",
             f"After the image: {later}" if later else ""]  # fmt: skip
    return "\n".join(p for p in parts if p) or None


def _split_long(paragraph: Paragraph, max_tokens: int) -> list[Paragraph]:
    if estimate_tokens(paragraph.text) <= max_tokens:
        return [paragraph]
    pieces, current = [], ""
    for sentence in SENTENCE_END.split(paragraph.text):
        while estimate_tokens(sentence) > max_tokens:  # a single huge "sentence"
            cut = max_tokens * 4
            pieces.append(sentence[:cut])
            sentence = sentence[cut:]
        if current and estimate_tokens(current) + estimate_tokens(sentence) > max_tokens:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return [Paragraph(p, paragraph.page) for p in pieces]


def _table_chunks(out: Assembled, model: TableModel, index, section, block, max_tokens, intro):
    header = f"Table: {model.title}" if model.title else "Table"
    if model.notes[1:]:
        header += " (" + "; ".join(model.notes[1:]) + ")"
    if intro:
        header += f"\n{intro}"
    lines, size = [], estimate_tokens(header)
    for line in row_lines(model):
        if lines and size + estimate_tokens(line) > max_tokens:
            out.chunks.append(_table_chunk(header, lines, section, block, index))
            lines, size = [], estimate_tokens(header)
        lines.append(line[: max_tokens * 4])
        size += estimate_tokens(lines[-1])
    if lines:
        out.chunks.append(_table_chunk(header, lines, section, block, index))


def _table_chunk(header, lines, section, block, index) -> ChunkDraft:
    text = header + "\n" + "\n".join(lines)
    return ChunkDraft("table", text, section, block.page, block.page_end, index)


def _merge_continued_tables(blocks: list[Block]) -> list[Block]:
    """Join a PDF table that continues on the next page into one table."""
    out: list[Block] = []
    last_table: TableBlock | None = None
    for block in blocks:
        if not isinstance(block, TableBlock):
            last_table = None  # anything in between means the table really ended
        else:
            if (
                last_table is not None
                and block.page is not None
                and last_table.page_end is not None
                and block.page == last_table.page_end + 1
                and _width(block.grid) == _width(last_table.grid)
            ):
                rows = block.grid[1:] if block.grid[:1] == last_table.grid[:1] else block.grid
                last_table.grid = last_table.grid + rows
                last_table.page_end = block.page
                continue
            block = TableBlock(list(block.grid), block.page, block.page_end, block.title)
            last_table = block
        out.append(block)
    return out


def _width(grid) -> int:
    return max((len(r) for r in grid), default=0)
