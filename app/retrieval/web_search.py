"""Web search for questions the documents and general knowledge cannot answer.

Tavily (https://tavily.com) is used: a search API made for LLM apps that returns the text of
each result, not just links. Its free plan gives 1,000 searches a month (1 credit per basic
search) and needs no card. Set TAVILY_API_KEY in .env to turn web search on.

Only the user's question is sent, never document text. The agent decides when to search:
never for questions about the user's own organization, so internal topics stay inside.
"""

import logging
from dataclasses import dataclass

import httpx

log = logging.getLogger("web")

TAVILY_URL = "https://api.tavily.com/search"
MAX_CONTENT = 1500  # characters of each result given to the answer step


class WebSearchError(Exception):
    """The search failed; the message is safe to show."""


@dataclass
class WebResult:
    title: str
    url: str
    content: str
    score: float = 0.0


class TavilySearch:
    def __init__(
        self,
        api_key: str,
        *,
        max_results: int = 5,
        timeout_s: float = 20,
        transport: httpx.BaseTransport | None = None,
    ):
        self.max_results = max_results
        self._http = httpx.Client(
            timeout=timeout_s,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def search(self, query: str) -> list[WebResult]:
        body = {
            "query": query[:400],
            "search_depth": "basic",  # 1 credit
            "max_results": self.max_results,
            "include_answer": False,  # the agent writes and checks its own answer
            "include_raw_content": False,
        }
        try:
            response = self._http.post(TAVILY_URL, json=body)
        except httpx.HTTPError as exc:
            raise WebSearchError(f"web search could not be reached ({type(exc).__name__})") from exc
        if response.status_code in (401, 403):
            raise WebSearchError("web search refused the API key (check TAVILY_API_KEY)")
        if response.status_code == 429:
            raise WebSearchError("the web search quota is used up for now")
        if response.status_code >= 400:
            raise WebSearchError(f"web search failed (HTTP {response.status_code})")
        results = []
        for item in response.json().get("results", []):
            url = str(item.get("url") or "")
            content = " ".join(str(item.get("content") or "").split())
            if not url.startswith(("http://", "https://")) or not content:
                continue
            results.append(
                WebResult(
                    title=" ".join(str(item.get("title") or url).split())[:200],
                    url=url[:2000],
                    content=content[:MAX_CONTENT],
                    score=float(item.get("score") or 0),
                )
            )
        return results
