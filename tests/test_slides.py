"""PowerPoint parsing and ingestion."""

import io

import pytest
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches
from sqlalchemy import select

from app.db.models import Chunk, DocumentVersion, ImageRecord, TableCell
from app.ingestion.blocks import BadDocument, Heading, ImageBlock, Paragraph, TableBlock
from app.ingestion.parsers import parse_file
from app.ingestion.service import add_file
from app.ingestion.slides import parse_pptx
from tests.conftest import png
from tests.test_ingestion import env  # noqa: F401  (fixture)


def make_pptx() -> bytes:
    deck = Presentation()
    layouts = deck.slide_layouts
    title_only, title_content, blank = layouts[5], layouts[1], layouts[6]

    slide = deck.slides.add_slide(title_content)
    slide.shapes.title.text = "Quarterly Review"
    body = slide.placeholders[1].text_frame
    body.text = "Revenue grew 12% year over year."
    point = body.add_paragraph()
    point.text = "Cloud led the growth."
    point.level = 1
    slide.notes_slide.notes_text_frame.text = "Mention the new region launch."

    slide = deck.slides.add_slide(title_only)
    slide.shapes.title.text = "Revenue by Segment"
    data = CategoryChartData()
    data.categories = ["Q1", "Q2", "Q3"]
    data.add_series("Cloud", (10.5, 12.0, 14.25))
    data.add_series("Devices", (8.0, 7.5, 7.0))
    chart = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(1), Inches(2), Inches(6), Inches(4), data
    ).chart
    chart.has_title = True
    chart.chart_title.text_frame.text = "Revenue (USD billions)"

    slide = deck.slides.add_slide(title_only)
    slide.shapes.title.text = "Headcount"
    table = slide.shapes.add_table(3, 2, Inches(1), Inches(2), Inches(4), Inches(1.5)).table
    for r, row in enumerate([["Team", "People"], ["Sales", "40"], ["Engineering", "65"]]):
        for c, value in enumerate(row):
            table.cell(r, c).text = value

    slide = deck.slides.add_slide(blank)  # no title: named by its number
    picture = slide.shapes.add_picture(io.BytesIO(png(400, 300)), Inches(1), Inches(1))
    picture._element.xpath("./p:nvPicPr/p:cNvPr")[0].set("descr", "Map of office locations")
    slide.shapes.add_picture(io.BytesIO(png(40, 40)), Inches(7), Inches(1))  # an icon
    group = slide.shapes.add_group_shape()
    box = group.shapes.add_textbox(Inches(1), Inches(5), Inches(4), Inches(1))
    box.text_frame.text = "Offices open in three new cities."
    buffer = io.BytesIO()
    deck.save(buffer)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def pptx_bytes() -> bytes:
    return make_pptx()


def test_slides_become_sections_with_text_bullets_and_notes(pptx_bytes):
    parsed = parse_pptx(pptx_bytes)
    assert parsed.page_count == 4
    headings = [(b.page, b.text) for b in parsed.blocks if isinstance(b, Heading)]
    assert headings == [
        (1, "Slide 1: Quarterly Review"),
        (2, "Slide 2: Revenue by Segment"),
        (3, "Slide 3: Headcount"),
        (4, "Slide 4"),
    ]
    texts = [(b.page, b.text) for b in parsed.blocks if isinstance(b, Paragraph)]
    assert (1, "Revenue grew 12% year over year.") in texts
    assert (1, "  - Cloud led the growth.") in texts
    assert (1, "Speaker notes: Mention the new region launch.") in texts
    assert (4, "Offices open in three new cities.") in texts  # inside a group
    assert not any("Quarterly Review" in t for _, t in texts)  # the title is not repeated


def test_charts_are_read_from_their_data_and_tables_kept(pptx_bytes):
    tables = [b for b in parse_pptx(pptx_bytes).blocks if isinstance(b, TableBlock)]
    chart, headcount = tables
    assert chart.page == 2 and chart.title == "Chart: Revenue (USD billions)"
    assert chart.grid == [
        ["Category", "Cloud", "Devices"],
        ["Q1", 10.5, 8.0],
        ["Q2", 12.0, 7.5],
        ["Q3", 14.25, 7.0],
    ]
    assert headcount.page == 3
    assert headcount.grid == [["Team", "People"], ["Sales", "40"], ["Engineering", "65"]]


def test_pictures_keep_alt_text_and_icons_are_dropped(pptx_bytes):
    images = [b for b in parse_pptx(pptx_bytes).blocks if isinstance(b, ImageBlock)]
    assert [(i.page, i.width, i.caption_hint) for i in images] == [
        (4, 400, "Map of office locations")
    ]


def test_damaged_pptx_fails_as_bad_document():
    with pytest.raises(BadDocument):
        parse_file(b"not a presentation", "deck.pptx")


def test_pptx_is_ingested_with_slide_numbers_and_exact_chart_cells(env, pptx_bytes):  # noqa: F811
    db, blobs, worker, _llm = env
    with db.session() as session:
        add_file(session, blobs, pptx_bytes, "review.pptx")
    worker.run_until_idle(kinds=("parse",))
    with db.session() as session:
        version = session.scalars(select(DocumentVersion)).one()
        assert version.status == "ready" and version.page_count == 4
        chunks = session.scalars(select(Chunk)).all()
        growth = next(c for c in chunks if "Revenue grew 12%" in c.text)
        assert growth.page_start == 1 and growth.section == ["Slide 1: Quarterly Review"]
        cell = session.scalars(
            select(TableCell).where(TableCell.row_label == "Q3", TableCell.column_label == "Cloud")
        ).one()
        assert cell.value_num == 14.25
        image = session.scalars(select(ImageRecord)).one()
        assert image.page == 4 and image.caption_hint == "Map of office locations"
        assert "Offices open in three new cities." in (image.context or "")
