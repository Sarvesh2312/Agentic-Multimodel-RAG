"""Thin HTTP client for the API, used by the Streamlit pages."""

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class Client:
    def __init__(self, token: str | None = None, base_url: str = API_URL):
        self.token = token
        self._http = httpx.Client(base_url=base_url, timeout=httpx.Timeout(30, read=300))

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _check(self, response: httpx.Response) -> Any:
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ApiError(response.status_code, str(detail))
        if response.status_code == 204 or not response.content:
            return None
        if response.headers.get("content-type", "").startswith("application/json"):
            return response.json()
        return response.content

    def get(self, path: str, **params) -> Any:
        return self._check(self._http.get(path, params=params, headers=self._headers()))

    def post(self, path: str, body: dict | None = None, **kwargs) -> Any:
        return self._check(self._http.post(path, json=body, headers=self._headers(), **kwargs))

    def login(self, name: str, password: str) -> dict:
        data = self.post("/auth/login", {"name": name, "password": password})
        self.token = data["token"]
        return data["user"]

    def upload(self, name: str, data: bytes, form: dict[str, str]) -> dict:
        response = self._http.post(
            "/documents", headers=self._headers(), files={"file": (name, data)}, data=form
        )
        return self._check(response)

    def transcribe(self, data: bytes, filename: str = "question.wav") -> dict:
        response = self._http.post(
            "/transcribe",
            headers=self._headers(),
            files={"audio": (filename, data, "audio/wav")},
            timeout=120,
        )
        return self._check(response)

    def add_url(self, body: dict) -> dict:
        # Fetching a page and its images can take a while.
        return self.post("/documents/url", body, timeout=120)

    def stream_query(self, body: dict) -> Iterator[tuple[str, dict]]:
        """Yield (event, data) pairs from the server-sent event stream."""
        with self._http.stream(
            "POST", "/query/stream", json=body, headers=self._headers()
        ) as response:
            if response.status_code >= 400:
                response.read()
                self._check(response)
            event = None
            for line in response.iter_lines():
                if line.startswith("event: "):
                    event = line.removeprefix("event: ")
                elif line.startswith("data: ") and event:
                    yield event, json.loads(line.removeprefix("data: "))
                    event = None
