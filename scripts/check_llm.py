"""Send one small structured request to every configured model that has a key.

Run from the project root: uv run python -m scripts.check_llm
"""

import io

from PIL import Image as PILImage
from pydantic import BaseModel

from app.config import get_settings
from app.llm.provider import CloudLLM, Image, LLMError
from app.llm.store import LLMStore


class Answer(BaseModel):
    answer: str


def main() -> None:
    settings = get_settings()
    buffer = io.BytesIO()
    PILImage.new("RGB", (64, 64), "red").save(buffer, "PNG")
    checks = [
        ("text", settings.llm_text_models, "What is the capital of France?", None),
        ("vision", settings.llm_vision_models, "What colour is this image?", buffer.getvalue()),
    ]
    for kind, models, prompt, image in checks:
        for target in models.split(","):
            single = settings.model_copy(
                update={"llm_text_models": target, "llm_vision_models": target, "llm_max_wait_s": 0}
            )
            llm = CloudLLM(single, LLMStore(settings.data_dir / "llm.sqlite"))
            try:
                reply = llm.structured(prompt, Answer, images=[Image(image)] if image else None)
                print(f"OK    {kind:6} {target}: {reply.answer}")
            except LLMError as exc:
                print(f"FAIL  {kind:6} {target}: {exc}")


if __name__ == "__main__":
    main()
