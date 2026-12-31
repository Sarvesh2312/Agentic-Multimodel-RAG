"""Web pages: HTML parsing, safe fetching and adding a page through the API."""

import io

import httpx
import pytest
from PIL import Image
from sqlalchemy import select

from app.db.models import Chunk, ImageRecord, WebSource
from app.ingestion.blocks import BadDocument, Heading, ImageBlock, Paragraph, TableBlock
from app.ingestion.fetch import Fetcher, FetchError, filename_for
from app.ingestion.parsers import parse_file
from app.ingestion.web import content_digest, decode, page_info, parse_html
from tests.test_api import Api

PUBLIC_IP = "93.184.216.34"


def png(width=400, height=300) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "teal").save(buffer, "PNG")
    return buffer.getvalue()


PAGE = """<!DOCTYPE html><html><head>
<meta charset="utf-8"><title>Travel Handbook</title>
<meta property="article:modified_time" content="2025-03-14T10:00:00Z">
<script>track()</script><style>p {color: red}</style></head>
<body>
<header><a href="/">Home</a> <a href="/blog">Blog</a></header>
<nav><ul><li><a href="/a">Products</a></li><li><a href="/b">Pricing</a></li></ul></nav>
<div class="cookie-banner">We use cookies. Accept?</div>
<main><article>
<h1>Travel Handbook</h1>
<ul class="contents"><li><a href="#flights">Flights</a></li><li><a href="#hotels">Hotels</a>
</li><li><a href="#meals">Meals</a></li></ul>
<p>Employees book travel through the portal. This handbook explains what is allowed, who
approves it and how to claim expenses after a trip, with “curly quotes” kept intact.</p>
<h2 id="flights">Flights</h2>
<p>Economy class is the default for flights under <strong>six hours</strong>.</p>
<ul><li>Book at least 14 days ahead.<ul><li>Exceptions need approval.</li></ul></li>
<li>Use the preferred airline.</li></ul>
<h2 id="hotels">Hotel limits</h2>
<table><caption>Nightly hotel limits</caption>
<tr><th>City</th><th>Limit (USD)</th></tr>
<tr><td>London</td><td>250</td></tr>
<tr><td>Berlin</td><td>180</td></tr>
</table>
<figure><img src="/img/chart.png" alt="Hotel spend by city"><figcaption>Spend in 2024
</figcaption></figure>
<img src="/img/icon.png" alt="icon">
<div>Loose text in a div counts too.</div>
<p hidden>Hidden text must not appear.</p>
</article></main>
<aside>Related posts</aside>
<footer>Copyright 2025</footer>
</body></html>"""


def site(routes: dict[str, tuple[int, dict, bytes]]):
    """A fake web server: path -> (status, headers, body). Records the requests it gets."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        status, headers, body = routes.get(request.url.path, (404, {}, b"missing"))
        return httpx.Response(status, headers=headers, content=body)

    return httpx.MockTransport(handler), seen


def fetcher(routes, resolver=lambda host, port: [PUBLIC_IP], **kwargs):
    transport, seen = site(routes)
    return Fetcher(resolver=resolver, transport=transport, **kwargs), seen


HTML = {"content-type": "text/html; charset=utf-8"}
ROUTES = {
    "/handbook": (200, HTML, PAGE.encode()),
    "/img/chart.png": (200, {"content-type": "image/png"}, png()),
    "/img/icon.png": (200, {"content-type": "image/png"}, png(32, 32)),
}


# Parsing -------------------------------------------------------------------------------------


def test_main_content_is_kept_and_page_furniture_dropped():
    blocks = parse_html(PAGE.encode()).blocks
    text = " ".join(b.text for b in blocks if isinstance(b, Heading | Paragraph))
    for kept in ("Economy class is the default", "six hours", "Loose text in a div",
                 "“curly quotes”"):  # fmt: skip
        assert kept in text
    for dropped in ("Products", "Pricing", "cookies", "Related posts", "Copyright",
                    "track()", "color: red", "Hidden text", "Home"):  # fmt: skip
        assert dropped not in text
    # The "contents" list of in-page links is navigation, not content.
    assert not any(isinstance(b, Paragraph) and b.text == "- Hotels" for b in blocks)


def test_headings_lists_and_tables_keep_their_structure():
    blocks = parse_html(PAGE.encode()).blocks
    headings = [(b.level, b.text) for b in blocks if isinstance(b, Heading)]
    assert headings == [(1, "Travel Handbook"), (2, "Flights"), (2, "Hotel limits")]
    items = [b.text for b in blocks if isinstance(b, Paragraph) and b.text.startswith("- ")]
    assert items == [
        "- Book at least 14 days ahead.",
        "- Exceptions need approval.",
        "- Use the preferred airline.",
    ]
    (table,) = [b for b in blocks if isinstance(b, TableBlock)]
    assert table.title == "Nightly hotel limits"
    assert table.grid == [["City", "Limit (USD)"], ["London", "250"], ["Berlin", "180"]]


def test_spanned_cells_are_repeated_and_layout_tables_read_as_text():
    html = b"""<html><body><article><p>%s</p><table>
    <tr><th>Region</th><th colspan="2">Revenue</th></tr>
    <tr><td rowspan="2">EMEA</td><td>2024</td><td>10</td></tr>
    <tr><td>2025</td><td>12</td></tr></table>
    <table><tr><td>Just one layout cell</td></tr></table></article></body></html>""" % (b"x" * 250)
    blocks = parse_html(html).blocks
    (table,) = [b for b in blocks if isinstance(b, TableBlock)]
    assert table.grid == [
        ["Region", "Revenue", "Revenue"],
        ["EMEA", "2024", "10"],
        ["EMEA", "2025", "12"],
    ]
    assert any(isinstance(b, Paragraph) and b.text == "Just one layout cell" for b in blocks)


def test_page_title_and_date_come_from_metadata():
    info = page_info(PAGE.encode())
    assert info.title == "Travel Handbook" and info.date == "2025-03-14"
    bare = page_info(b"<html><body><p>No metadata here.</p></body></html>")
    assert bare.title is None and bare.date is None


def test_title_becomes_the_top_heading_when_the_page_has_no_h1():
    html = b"<html><head><title>Leave Policy</title></head><body><p>Ten days.</p></body></html>"
    blocks = parse_html(html).blocks
    assert isinstance(blocks[0], Heading) and blocks[0].text == "Leave Policy"


def test_text_encoding_is_detected():
    text = "Caf\u00e9 \u201cmenu\u201d"
    assert decode(text.encode("utf-8")) == text
    assert decode(text.encode("cp1252"), "windows-1252") == text
    assert decode("<meta charset='iso-8859-1'>Caf\u00e9".encode("latin-1")).endswith("Caf\u00e9")
    assert decode(b"\xff\xfe broken") is not None  # never fails


def test_parse_file_reads_saved_html_and_rejects_non_html():
    parsed = parse_file(PAGE.encode(), "handbook.html")
    assert any(isinstance(b, TableBlock) for b in parsed.blocks)
    assert parse_file(PAGE.encode(), "handbook.HTM").blocks
    with pytest.raises(BadDocument):
        parse_file(b"", "empty.html")


def test_digest_ignores_scripts_and_tracking_that_change_every_load():
    first = PAGE.replace("track()", "track('visit-1')").encode()
    second = PAGE.replace("track()", "track('visit-2')").encode()
    assert first != second and content_digest(first) == content_digest(second)
    changed = PAGE.replace("six hours", "eight hours").encode()
    assert content_digest(changed) != content_digest(first)


# Fetching ------------------------------------------------------------------------------------


def test_page_is_fetched_with_its_content_images_inlined():
    f, seen = fetcher(ROUTES)
    page = f.page("https://example.com/handbook")
    assert page.suffix == ".html" and page.url == "https://example.com/handbook"
    images = [b for b in parse_html(page.data).blocks if isinstance(b, ImageBlock)]
    assert [(i.width, i.height, i.caption_hint) for i in images] == [
        (400, 300, "Hotel spend by city")
    ]  # the 32 px icon was downloaded but is too small to keep
    # Connected to the checked address, while keeping the host name for HTTP and TLS.
    request = seen[0]
    assert request.url.host == PUBLIC_IP and request.headers["host"] == "example.com"
    assert request.extensions["sni_hostname"] == "example.com"
    assert "“curly quotes”" in page.data.decode("utf-8")


@pytest.mark.parametrize(
    "url, message",
    [
        ("file:///etc/passwd", "only http and https"),
        ("ftp://example.com/x", "only http and https"),
        ("http://user:pw@example.com/", "user name or password"),
        ("http://example.com:8080/", "standard ports"),
        ("http://127.0.0.1/", "private or internal"),
        ("http://[::1]/", "private or internal"),
        ("http://169.254.169.254/latest/meta-data/", "private or internal"),
        ("http://10.0.0.5/", "private or internal"),
        ("http://192.168.1.1/", "private or internal"),
        ("http://[::ffff:127.0.0.1]/", "private or internal"),
        ("http:///nohost", "no host name"),
    ],
)
def test_unsafe_addresses_are_refused_before_any_request(url, message):
    f, seen = fetcher(ROUTES)
    with pytest.raises(FetchError, match=message):
        f.page(url)
    assert seen == []


def test_host_names_that_resolve_to_internal_addresses_are_refused():
    f, seen = fetcher(ROUTES, resolver=lambda host, port: [PUBLIC_IP, "10.1.2.3"])
    with pytest.raises(FetchError, match="private or internal"):
        f.page("https://intranet.example.com/handbook")
    assert seen == []


def test_redirects_are_checked_at_every_hop():
    routes = {
        **ROUTES,
        "/old": (301, {"location": "/handbook"}, b""),
        "/evil": (302, {"location": "http://169.254.169.254/latest/meta-data/"}, b""),
        "/loop": (302, {"location": "/loop"}, b""),
    }
    f, _ = fetcher(routes)
    assert f.page("https://example.com/old").url == "https://example.com/handbook"
    f, seen = fetcher(routes)
    with pytest.raises(FetchError, match="private or internal"):
        f.page("https://example.com/evil")
    assert len(seen) == 1  # the internal address was never requested
    f, _ = fetcher(routes)
    with pytest.raises(FetchError, match="redirected more than"):
        f.page("https://example.com/loop")


def test_size_limit_type_and_http_errors():
    routes = {
        "/big": (200, HTML, b"<p>" + b"x" * 5000 + b"</p>"),
        "/zip": (200, {"content-type": "application/zip"}, b"PK"),
        "/gone": (410, HTML, b"gone"),
        "/report.pdf": (200, {"content-type": "application/pdf"}, b"%PDF-1.4"),
    }
    f, _ = fetcher(routes, max_page_bytes=1000)
    with pytest.raises(FetchError, match="larger than"):
        f.page("https://example.com/big")
    with pytest.raises(FetchError, match="application/zip"):
        f.page("https://example.com/zip")
    with pytest.raises(FetchError, match="HTTP 410"):
        f.page("https://example.com/gone")
    assert f.page("https://example.com/report.pdf").suffix == ".pdf"


def test_filenames_are_readable_and_safe():
    assert filename_for("https://documentation.ai/blog/how-to-write", ".html") == (
        "documentation.ai-blog-how-to-write.html"
    )
    assert filename_for("https://x.com/a/report.pdf", ".pdf") == "x.com-a-report.pdf"
    assert filename_for("https://x.com/../../etc?q=1", ".html") == "x.com-..-..-etc.html"
    assert "/" not in filename_for("https://x.com/a b/c%2Fd", ".html")


# API -----------------------------------------------------------------------------------------


@pytest.fixture
def web_api(kb):
    api = Api(kb)

    def resolver(host, port):
        return ["127.0.0.1"] if host == "localhost" else [PUBLIC_IP]

    api.services.fetcher, api.seen = fetcher(ROUTES, resolver=resolver)
    return api


def test_added_page_is_parsed_indexed_and_cited_with_its_source(web_api):
    api = web_api
    headers = api.login("fiona")
    response = api.client.post(
        "/documents/url", json={"url": "https://example.com/handbook"}, headers=headers
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["document"] == "Travel Handbook" and body["created"]
    api.kb.worker.run_until_idle()
    version = api.client.get(f"/versions/{body['version_id']}", headers=headers).json()
    assert version["status"] == "ready", version
    assert version["source_url"] == "https://example.com/handbook"
    assert version["doc_date"] == "2025-03-14"  # from the page's metadata
    assert version["filename"] == "example.com-handbook.html"
    with api.kb.db.session() as session:
        chunks = session.scalars(select(Chunk).where(Chunk.version_id == version["id"])).all()
        text = " ".join(c.text for c in chunks)
        assert "Economy class is the default" in text and "cookies" not in text
        assert session.scalar(select(ImageRecord).where(ImageRecord.version_id == version["id"]))
        assert session.get(WebSource, version["id"]).url == "https://example.com/handbook"
    # Visible only to finance and admins, like an upload.
    other = api.client.get(f"/versions/{body['version_id']}", headers=api.login("sam"))
    assert other.status_code == 404
    # The same page again, unchanged: no new version.
    again = api.client.post(
        "/documents/url", json={"url": "https://example.com/handbook"}, headers=headers
    )
    assert again.json()["created"] is False


def test_name_department_and_date_can_be_given(web_api):
    response = web_api.client.post(
        "/documents/url",
        json={
            "url": "https://example.com/handbook",
            "document_name": "Handbook (web)",
            "department": "finance",
            "doc_date": "2024",
        },
        headers=web_api.login("admin"),
    )
    assert response.status_code == 201, response.text
    assert response.json()["document"] == "Handbook (web)"


@pytest.mark.parametrize(
    "user, url, code, detail",
    [
        ("guest", "https://example.com/handbook", 403, "own department"),
        ("fiona", "http://localhost/users", 400, "private or internal"),
        ("fiona", "https://example.com/missing", 400, "HTTP 404"),
        ("fiona", "not a url at all", 400, "only http and https"),
    ],
)
def test_url_errors_are_reported_clearly(web_api, user, url, code, detail):
    response = web_api.client.post("/documents/url", json={"url": url}, headers=web_api.login(user))
    assert response.status_code == code, response.text
    assert detail in response.json()["detail"]
