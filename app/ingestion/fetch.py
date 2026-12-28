"""Fetch a web page for the knowledge base, safely.

The server fetches URLs that users type, so it must not become a way into the internal
network (server-side request forgery). Every request, including each redirect and each
image:
- uses http or https on the standard ports, with no user name or password in the URL;
- resolves the host and refuses it unless every address is public (no loopback, private,
  link-local such as cloud metadata at 169.254.169.254, or reserved addresses);
- connects to the address it checked, so DNS cannot change between check and connect;
- stops at a size limit and a timeout.

Images inside the page's main content are downloaded the same way and inlined as data: URIs,
so the stored HTML is a complete snapshot and parsing never goes online.
"""

import base64
import ipaddress
import re
import socket
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx
import lxml.html
from lxml import etree

from app.ingestion.blocks import BadDocument
from app.ingestion.web import content_root, decode

USER_AGENT = "KnowledgeBaseBot/1.0 (+document ingestion)"
MAX_PAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGES = 25
MAX_REDIRECTS = 5
TIMEOUT_S = 20
PORTS = {"http": 80, "https": 443}
# Content types a link may point to, and the file type they are stored as.
DOCUMENT_TYPES = {
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
}
IMAGE_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp"}

Resolver = Callable[[str, int], list[str]]


class FetchError(ValueError):
    """The URL cannot be fetched; the message is safe to show to the user."""


@dataclass
class Fetched:
    url: str  # after redirects
    content_type: str
    data: bytes
    charset: str | None = None

    @property
    def suffix(self) -> str:
        return DOCUMENT_TYPES[self.content_type]


def resolve(host: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise FetchError(f"the address {host!r} could not be found") from exc
    return sorted({info[4][0] for info in infos}, key=lambda a: (":" in a, a))  # IPv4 first


class Fetcher:
    def __init__(
        self,
        *,
        resolver: Resolver = resolve,
        transport: httpx.BaseTransport | None = None,
        max_page_bytes: int = MAX_PAGE_BYTES,
    ):
        self.resolver = resolver
        self.max_page_bytes = max_page_bytes
        self._http = httpx.Client(
            transport=transport,
            timeout=TIMEOUT_S,
            follow_redirects=False,
            headers={"User-Agent": USER_AGENT},
        )

    def page(self, url: str) -> Fetched:
        """The document at url, with images inlined when it is an HTML page."""
        fetched = self.get(url, DOCUMENT_TYPES, self.max_page_bytes)
        if fetched.suffix == ".html":
            text = decode(fetched.data, fetched.charset)
            fetched.data = self._inline_images(text, fetched.url)
        return fetched

    def get(self, url: str, accept, max_bytes: int) -> Fetched:
        for _ in range(MAX_REDIRECTS + 1):
            target, host, address = self._check(url)
            request = self._http.build_request(
                "GET",
                target,
                headers={"Host": _host_header(url)},
                extensions={"sni_hostname": host},
            )
            try:
                response = self._http.send(request, stream=True)
            except httpx.TimeoutException as exc:
                raise FetchError("the site did not answer in time") from exc
            except httpx.HTTPError as exc:
                raise FetchError(f"the site could not be reached ({type(exc).__name__})") from exc
            try:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise FetchError("the site sent a redirect without a target")
                    url = urljoin(url, location)
                    continue
                if response.status_code >= 400:
                    raise FetchError(f"the site answered HTTP {response.status_code}")
                header = response.headers.get("content-type", "")
                content_type = header.split(";")[0].strip().lower()
                charset = re.search(r"charset=[\"']?([\w.:-]+)", header, re.IGNORECASE)
                if content_type not in accept:
                    raise FetchError(
                        f"the link points to {content_type or 'an unknown type'}, not a web "
                        "page, PDF, Word, Excel or PowerPoint file"
                    )
                declared = response.headers.get("content-length", "")
                if declared.isdigit() and int(declared) > max_bytes:
                    raise FetchError(f"the file is larger than {max_bytes // 2**20} MB")
                data = bytearray()
                for piece in response.iter_bytes():
                    data += piece
                    if len(data) > max_bytes:
                        raise FetchError(f"the file is larger than {max_bytes // 2**20} MB")
                return Fetched(url, content_type, bytes(data), charset and charset.group(1))
            except httpx.HTTPError as exc:
                raise FetchError(f"the download failed ({type(exc).__name__})") from exc
            finally:
                response.close()
        raise FetchError(f"the site redirected more than {MAX_REDIRECTS} times")

    def _check(self, url: str) -> tuple[str, str, str]:
        """Validate url; return it rewritten to the checked IP, its host and that IP."""
        parts = urlsplit(url.strip())
        scheme = parts.scheme.lower()
        if scheme not in PORTS:
            raise FetchError("only http and https links can be added")
        if parts.username or parts.password:
            raise FetchError("links with a user name or password are not accepted")
        host = (parts.hostname or "").rstrip(".").lower()
        if not host:
            raise FetchError("the link has no host name")
        try:
            port = parts.port or PORTS[scheme]
        except ValueError as exc:
            raise FetchError("the link has an invalid port") from exc
        if port != PORTS[scheme]:
            raise FetchError("only the standard ports (80 and 443) are allowed")
        addresses = [host] if _is_ip(host) else self.resolver(host, port)
        if not addresses:
            raise FetchError(f"the address {host!r} could not be found")
        for address in addresses:
            if not ipaddress.ip_address(address).is_global:
                raise FetchError("links to private or internal addresses are not allowed")
        address = addresses[0]
        netloc = f"[{address}]" if ":" in address else address
        path = parts.path or "/"
        return urlunsplit((scheme, netloc, path, parts.query, "")), host, address

    def _inline_images(self, text: str, base_url: str) -> bytes:
        """The page as UTF-8, with the images of its main content inlined as data: URIs."""
        text = re.sub(r"^\s*<\?xml[^>]*\?>", "", text)
        try:
            doc = lxml.html.document_fromstring(text)
            root = content_root(text.encode("utf-8"))
        except (ValueError, etree.ParserError, BadDocument):
            return text.encode("utf-8")  # the parser reports the problem
        head = doc.find("head")
        if head is not None:
            for meta in head.xpath("meta[@charset or @http-equiv]"):
                head.remove(meta)
            head.insert(0, lxml.html.Element("meta", charset="utf-8"))
        wanted = {_image_url(img, base_url) for img in root.iter("img")}
        wanted.discard(None)
        done: dict[str, str | None] = {}
        for img in doc.iter("img"):
            url = _image_url(img, base_url)
            if url not in wanted:
                continue
            if url not in done:
                if len(done) >= MAX_IMAGES:
                    break
                try:
                    image = self.get(url, IMAGE_TYPES, MAX_IMAGE_BYTES)
                    encoded = base64.b64encode(image.data).decode()
                    done[url] = f"data:{image.content_type};base64,{encoded}"
                except FetchError:
                    done[url] = None
            if done[url]:
                img.set("src", done[url])
                for attr in ("srcset", "data-src", "data-srcset", "loading"):
                    img.attrib.pop(attr, None)
        return lxml.html.tostring(doc, encoding="utf-8", doctype="<!DOCTYPE html>")


def _image_url(img, base_url: str) -> str | None:
    src = img.get("src") or img.get("data-src") or ""
    srcset = img.get("srcset") or img.get("data-srcset")
    if srcset and (not src or src.startswith("data:")):
        src = srcset.split(",")[-1].strip().split(" ")[0]  # the largest candidate
    src = src.strip()
    if not src or src.startswith("data:"):
        return None
    url = urljoin(base_url, src)
    return url if urlsplit(url).scheme in PORTS and not url.lower().endswith(".svg") else None


def _host_header(url: str) -> str:
    parts = urlsplit(url.strip())
    return parts.hostname or ""


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def filename_for(url: str, suffix: str) -> str:
    """A readable file name for a fetched page, e.g. documentation.ai-blog-how-to.html."""
    parts = urlsplit(url)
    slug = "-".join(p for p in (parts.hostname or "page", *parts.path.split("/")) if p)
    slug = "".join(c if c.isalnum() or c in ".-_" else "-" for c in slug)[:150].strip("-.")
    if slug.lower().endswith(suffix):
        slug = slug[: -len(suffix)]
    return f"{slug or 'page'}{suffix}"
