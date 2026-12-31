from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")
    openrouter_api_key: SecretStr = SecretStr("")
    # Web search for questions neither the documents nor general knowledge answer
    # (https://tavily.com, free plan: 1,000 searches a month). Empty turns it off.
    tavily_api_key: SecretStr = SecretStr("")
    # Answer from the model's own knowledge when the documents do not answer, clearly
    # marked as such. Users can still choose documents only, per question.
    allow_general_knowledge: bool = True
    # Reuse verified answers to repeated questions, and web search results for an hour, so
    # they cost no LLM calls (see app/agent/cache.py). The benchmarks always bypass it.
    answer_cache: bool = True

    # Comma-separated "provider:model" entries, tried in order.
    # Flash-lite first: its token-per-minute limit fits long answer prompts; Groq's 8,000
    # tokens a minute would make those wait. Groq stays as fallback and serves the judge.
    llm_text_models: str = (
        "google:gemini-3.1-flash-lite,"
        "groq:openai/gpt-oss-120b,"
        "google:gemini-helium,"
        "openrouter:z-ai/glm-5.3:free"
    )
    llm_vision_models: str = (
        "google:gemini-3.1-flash-lite,"
        "google:gemini-helium,"
        "openrouter:nvidia/nemotron-3.5-super-vl:free"
    )
    # Independent judge for the evaluation: a different model first, to limit self-preference.
    llm_judge_models: str = (
        "groq:openai/gpt-oss-120b,google:gemini-helium,google:gemini-3.1-flash-lite"
    )
    # Speech to text for spoken questions, most accurate first (see app/llm/speech.py).
    stt_models: str = (
        "groq:whisper-large-v3,groq:whisper-large-v3-turbo,google:gemini-3.1-flash-lite"
    )
    stt_language: str = "en"  # ISO 639-1; empty lets Whisper detect it
    llm_timeout_s: float = 90
    # Hedged requests: a call with no reply after this many seconds is also sent to the next
    # model, and the first good reply wins. 8 s is about the 90th percentile of the first
    # model's reply time, so roughly 1 call in 10 costs a second call. 0 turns it off.
    llm_hedge_after_s: float = 8
    # Longest time one call may wait for a rate limit to clear before failing.
    llm_max_wait_s: float = 65

    data_dir: Path = Path("data")
    database_url: str = "sqlite:///data/app.sqlite"
    blob_dir: Path = Path("data/blobs")

    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_exe: Path = Path("data/qdrant-server/qdrant.exe")
    qdrant_storage: Path = Path("data/qdrant-storage")
    # False when Qdrant runs elsewhere (Docker Compose): wait for it, never start it.
    qdrant_manage: bool = True
    model_dir: Path = Path("data/models")
    # ONNX threads per model; low because this laptop has little RAM and 4 cores.
    model_threads: int = 2
    # Where indexing runs (document chunks and images): "auto" uses a GPU when ONNX Runtime
    # has one (DirectML on Windows, CUDA on Linux), "gpu" warns if there is none, "cpu"
    # never uses one. Single queries always run on the CPU, which is faster for them.
    model_device: str = "auto"


@lru_cache
def get_settings() -> Settings:
    return Settings()
