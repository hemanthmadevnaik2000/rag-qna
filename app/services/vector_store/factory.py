from app.services.vector_store.base import BaseVectorStore
from app.core.config import settings

_instance: BaseVectorStore | None = None


def get_vector_store() -> BaseVectorStore:
    """Return a singleton vector store instance based on config."""
    global _instance
    if _instance is None:
        _instance = _create_vector_store(settings.vector_store_type)
    return _instance


def _create_vector_store(store_type: str) -> BaseVectorStore:
    if store_type == "chroma":
        from app.services.vector_store.chroma import ChromaVectorStore
        return ChromaVectorStore()
    # Add more backends here:
    # elif store_type == "pinecone":
    #     from app.services.vector_store.pinecone import PineconeVectorStore
    #     return PineconeVectorStore()
    else:
        raise ValueError(f"Unknown vector store type: {store_type}")
