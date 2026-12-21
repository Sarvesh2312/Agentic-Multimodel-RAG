from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")
    openrouter_api_key: SecretStr = SecretStr("")

    # Comma-separated "provider:model" entries, tried in order.
    llm_text_models: str = (
        "groq:openai/gpt-oss-120b,"
        "google:gemini-3.1-flash-lite,"
        "google:gemini-helium,"
        "openrouter:z-ai/glm-5.3:free"
    )
    llm_vision_models: str = (
        "google:gemini-3.1-flash-lite,"
        "google:gemini-helium,"
        "openrouter:nvidia/nemotron-3.5-super-vl:free"
    )
    llm_timeout_s: float = 90
    # Longest time one call may wait for a rate limit to clear before failing.
    llm_max_wait_s: float = 65

    data_dir: Path = Path("data")
    database_url: str = "sqlite:///data/app.sqlite"
    blob_dir: Path = Path("data/blobs")

    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_exe: Path = Path("data/qdrant-server/qdrant.exe")
    qdrant_storage: Path = Path("data/qdrant-storage")
    model_dir: Path = Path("data/models")
    # ONNX threads per model; low because this laptop has little RAM and 4 cores.
    model_threads: int = 2


@lru_cache
def get_settings() -> Settings:
    return Settings()
