import pymupdf

from app.ingestion.blocks import Heading, ImageBlock, Paragraph, TableBlock
from app.ingestion.chunking import assemble
from app.ingestion.office import parse_docx, parse_xlsx
from app.ingestion.parsers import parse_file
from app.ingestion.pdf import parse_pdf


def texts(blocks, kind):
    return [b.text for b in blocks if isinstance(b, kind)]


def test_pdf_headings_paragraphs_and_boilerplate(pdf_bytes):
    parsed = parse_pdf(pdf_bytes)
    assert parsed.page_count == 4
    headings = [(b.text, b.level) for b in parsed.blocks if isinstance(b, Heading)]
    assert headings == [
        ("1 Database Infrastructure", 1),
        ("1.1 Connection Pooling", 2),
        ("2 Cooling System", 1),
    ]
    paragraphs = texts(parsed.blocks, Paragraph)
    assert not any("ACME Infrastructure Manual" in p or p.startswith("Page ") for p in paragraphs)
    assert any("open server connections low" in p for p in paragraphs)  # hyphenation re-joined


def test_pdf_keeps_figures_and_drops_icons(pdf_bytes):
    images = [b for b in parse_pdf(pdf_bytes).blocks if isinstance(b, ImageBlock)]
    assert len(images) == 1
    assert images[0].page == 2
    assert images[0].caption_hint == "Figure 1: Cooling loop overview"


def test_pdf_outline_is_used_for_headings(pdf_bytes):
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    doc.insert_page(0, text="ACME Infrastructure Manual - cover")
    doc.set_toc(
        [
            [1, "ACME Infrastructure Manual", 1],  # the cover's own title: not a section
            [1, "1 Database Infrastructure", 2],
            [1, "2 Cooling System", 3],
        ]
    )
    blocks = parse_pdf(doc.tobytes()).blocks
    headings = [(b.text, b.page) for b in blocks if isinstance(b, Heading)]
    # With an outline, font guesses are off: "1.1 Connection Pooling" stays body text.
    assert headings == [("1 Database Infrastructure", 2), ("2 Cooling System", 3)]
    paragraphs = texts(blocks, Paragraph)
    assert "1 Database Infrastructure" not in paragraphs  # not repeated as body text
    assert any("1.1 Connection Pooling" in p for p in paragraphs)


def test_docx_bold_headings_tables_and_images(docx_bytes):
    parsed = parse_docx(docx_bytes)
    headings = [(b.text, b.level) for b in parsed.blocks if isinstance(b, Heading)]
    assert headings == [
        ("OUR BUSINESS", 1),
        ("Share Repurchases", 2),
        ("Fiscal Year 2025 Compared with Fiscal Year 2024", 3),
    ]
    tables = [b for b in parsed.blocks if isinstance(b, TableBlock)]
    assert tables[0].grid[1] == ["Revenue", "281,724", "245,122"]
    assert sum(isinstance(b, ImageBlock) for b in parsed.blocks) == 1


def test_xlsx_sheets_indentation_and_hidden_sheets(xlsx_bytes):
    parsed = parse_xlsx(xlsx_bytes)
    assert [b.text for b in parsed.blocks if isinstance(b, Heading)] == ["Income Statements"]
    result = assemble(parsed.blocks)
    table = result.tables[0].model
    assert table.columns == ["2025", "2024"]
    assert [r.label for r in table.rows] == ["Revenue > Product", "Revenue > Total revenue"]
    assert result.chunks[0].section == ["Income Statements"]


def test_chunks_follow_sections_and_size_limit(docx_bytes):
    result = assemble(parse_docx(docx_bytes).blocks)
    text_chunks = [c for c in result.chunks if c.kind == "text"]
    assert text_chunks[0].section == ["OUR BUSINESS"]
    assert text_chunks[1].section == ["OUR BUSINESS", "Share Repurchases"]
    table_chunk = next(c for c in result.chunks if c.kind == "table")
    assert "Revenue: 2025 = 281,724; 2024 = 245,122" in table_chunk.text
    assert text_chunks[2].section == [
        "OUR BUSINESS",
        "Share Repurchases",
        "Fiscal Year 2025 Compared with Fiscal Year 2024",
    ]
    assert result.images[0].section == text_chunks[2].section

    long_text = "This sentence is about database pools. " * 200
    chunks = assemble([Heading("A", 1), Paragraph(long_text, 3)], max_tokens=100).chunks
    assert len(chunks) > 5
    assert all(len(c.text) // 4 <= 110 for c in chunks)
    assert all(c.page_start == 3 and c.section == ["A"] for c in chunks)


def test_pdf_tables_continuing_on_next_page_are_merged():
    blocks = [
        TableBlock([["Function", "Category"], ["Identify", "Asset Management"]], 5, 5),
        TableBlock([["Function", "Category"], ["Protect", "Access Control"]], 6, 6),
    ]
    result = assemble(blocks)
    assert len(result.tables) == 1
    assert result.tables[0].page_end == 6
    assert [r.label for r in result.tables[0].model.rows] == ["Identify", "Protect"]


def test_unsupported_type_is_rejected():
    import pytest

    with pytest.raises(ValueError, match="unsupported"):
        parse_file(b"abc", "notes.txt")


def test_table_lead_in_and_section_title_go_into_table_chunk():
    blocks = [
        Heading("Long-term Debt", 1),
        Paragraph("Interest rates rose during the year."),
        Paragraph("The components of long-term debt were as follows:"),
        TableBlock([["", "2025", "2024"], ["Notes", "40,152", "44,937"]]),
    ]
    result = assemble(blocks)
    text, table = result.chunks
    assert text.text == "Interest rates rose during the year."
    assert table.text.startswith(
        "Table: Long-term Debt\nThe components of long-term debt were as follows:\nNotes:"
    )
