from typing import List
import anthropic

from .base import BaseLLM, Message
from app.core.config import settings


class AnthropicLLM(BaseLLM):
    def __init__(self, model: str | None = None):
        self._model = model or settings.anthropic_model
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def chat(self, messages: List[Message]) -> str:
        # Anthropic separates system messages from the conversation
        system_content = ""
        conversation = []

        for m in messages:
            if m.role == "system":
                system_content += m.content + "\n"
            else:
                conversation.append({"role": m.role, "content": m.content})

        kwargs = {
            "model": self._model,
            "max_tokens": 2048,
            "messages": conversation,
        }
        if system_content.strip():
            kwargs["system"] = system_content.strip()

        response = self._client.messages.create(**kwargs)
        return response.content[0].text

    @property
    def provider(self) -> str:
        return "anthropic"

    @property
    def model(self) -> str:
        return self._model
