import io

import docx
import openpyxl
import pymupdf
import pytest
from openpyxl.styles import Alignment
from PIL import Image


def png(width: int, height: int, color=(30, 120, 200)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def pdf_bytes() -> bytes:
    """Four pages with a running header, page numbers, font-size headings and a figure."""
    doc = pymupdf.open()
    body = [
        "The production database uses PostgreSQL 16 and the application",
        "connects through PgBouncer. Connection pooling keeps the number",
        "of open server con-",
        "nections low under load.",
    ]
    for n in range(4):
        page = doc.new_page()
        page.insert_text((72, 40), "ACME Infrastructure Manual", fontsize=9)
        page.insert_text((300, 820), f"Page {n + 1}", fontsize=9)
        if n == 0:
            page.insert_text((72, 100), "1 Database Infrastructure", fontsize=18, fontname="hebo")
            for i, line in enumerate(body):
                page.insert_text((72, 140 + 14 * i), line, fontsize=11)
            page.insert_text((72, 230), "1.1", fontsize=11, fontname="hebo")
            page.insert_text((95, 230), "Connection Pooling", fontsize=11, fontname="hebo")
            page.insert_text((72, 260), "The maximum pool size is 100.", fontsize=11)
        if n == 1:
            page.insert_text((72, 100), "2 Cooling System", fontsize=18, fontname="hebo")
            page.insert_image(pymupdf.Rect(72, 150, 372, 350), stream=png(400, 260))
            page.insert_text((72, 370), "Figure 1: Cooling loop overview", fontsize=10)
            page.insert_image(pymupdf.Rect(72, 400, 92, 420), stream=png(40, 40))  # icon
        if n >= 2:
            page.insert_text((72, 100), f"Appendix text on page {n + 1}.", fontsize=11)
    return doc.tobytes()


@pytest.fixture
def docx_bytes() -> bytes:
    doc = docx.Document()
    for text, bold in [
        ("OUR BUSINESS", True),
        ("We build cloud services for enterprises.", False),
        ("Share Repurchases", True),
        ("We repurchased 32 million shares.", False),
        ("Fiscal Year 2025 Compared with Fiscal Year 2024", "italic"),
        ("Repurchases increased.", False),
    ]:
        run = doc.add_paragraph().add_run(text)
        run.bold = bool(bold)
        run.italic = bold == "italic"
    table = doc.add_table(rows=3, cols=3)
    for r, row in enumerate(
        [
            ["", "2025", "2024"],
            ["Revenue", "281,724", "245,122"],
            ["Net income", "101,832", "88,136"],
        ]
    ):
        for c, value in enumerate(row):
            table.cell(r, c).text = value
    doc.add_paragraph().add_run().add_picture(io.BytesIO(png(300, 200)))
    doc.add_paragraph("Closing remarks about the year.")
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


@pytest.fixture
def xlsx_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Income Statements"
    rows = [
        ["INCOME STATEMENTS"],
        ["(In millions)"],
        [None, 2025, 2024],
        ["Revenue:"],
        ["Product", 63946, 64773],
        ["Total revenue", 281724, 245122],
    ]
    for row in rows:
        ws.append(row)
    ws["A5"].alignment = Alignment(indent=1)
    ws["A6"].alignment = Alignment(indent=2)
    hidden = wb.create_sheet("Hidden")
    hidden.append(["secret", 1])
    hidden.sheet_state = "hidden"
    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


# Shared knowledge-base fixture for retrieval and agent tests.
from tests.kb import kb  # noqa: E402, F401
