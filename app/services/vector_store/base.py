from abc import ABC, abstractmethod
from typing import List
from dataclasses import dataclass


@dataclass
class Document:
    text: str
    metadata: dict  # must include at minimum: "source", "chunk_index"


@dataclass
class SearchResult:
    text: str
    metadata: dict
    score: float


class BaseVectorStore(ABC):
    """Abstract interface for vector stores. Implement this to add a new backend."""

    @abstractmethod
    def add_documents(self, kb_id: str, documents: List[Document]) -> None:
        """Embed and store a list of documents under the given knowledge base ID."""
        ...

    @abstractmethod
    def similarity_search(self, kb_id: str, query: str, top_k: int = 5) -> List[SearchResult]:
        """Return the top_k most relevant documents for the query."""
        ...

    @abstractmethod
    def delete_kb(self, kb_id: str) -> None:
        """Delete all documents associated with a knowledge base."""
        ...

    @abstractmethod
    def get_kb_info(self, kb_id: str) -> dict:
        """Return metadata about the knowledge base (e.g. chunk count)."""
        ...

    @abstractmethod
    def list_kbs(self) -> List[str]:
        """Return list of all knowledge base IDs."""
        ...
