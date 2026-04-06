from typing import List
from openai import OpenAI

from .base import BaseLLM, Message
from app.core.config import settings


class OpenAILLM(BaseLLM):
    def __init__(self, model: str | None = None):
        self._model = model or settings.openai_model
        self._client = OpenAI(api_key=settings.openai_api_key)

    def chat(self, messages: List[Message]) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
        )
        return response.choices[0].message.content

    @property
    def provider(self) -> str:
        return "openai"

    @property
    def model(self) -> str:
        return self._model
