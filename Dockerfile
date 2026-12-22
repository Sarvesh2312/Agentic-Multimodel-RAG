# One image for the API (with its ingestion worker) and the Streamlit UI.
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /bin/uv
ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY app app
COPY ui ui
COPY scripts scripts
COPY eval eval

# Runtime state (SQLite, uploads, model files) lives in /app/data, mounted as a volume.
RUN useradd --create-home --uid 10001 rag && mkdir -p /app/data && chown rag /app/data
USER rag

EXPOSE 8000 8501
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
