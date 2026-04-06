from abc import ABC, abstractmethod
from typing import List
from dataclasses import dataclass


@dataclass
class Message:
    role: str  # "system", "user", "assistant"
    content: str


class BaseLLM(ABC):
    """Abstract interface for LLM backends."""

    @abstractmethod
    def chat(self, messages: List[Message]) -> str:
        """Send a list of messages and return the assistant's reply."""
        ...

    @property
    @abstractmethod
    def provider(self) -> str:
        """Human-readable provider name, e.g. 'openai'."""
        ...

    @property
    @abstractmethod
    def model(self) -> str:
        """Model name being used."""
        ...
