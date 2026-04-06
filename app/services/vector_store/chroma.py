import time
from typing import List
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from .base import BaseVectorStore, Document, SearchResult
from app.core.config import settings
from app.core.logging import get_logger

log = get_logger(__name__)


class ChromaVectorStore(BaseVectorStore):
    def __init__(self):
        self._client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._embedder = SentenceTransformer(settings.embedding_model)

    def _embed(self, texts: List[str]) -> List[List[float]]:
        t0 = time.perf_counter()
        vectors = self._embedder.encode(texts, show_progress_bar=False).tolist()
        log.debug("Embedded %d text(s) in %.0fms", len(texts), (time.perf_counter() - t0) * 1000)
        return vectors

    def _collection(self, kb_id: str):
        return self._client.get_or_create_collection(
            name=kb_id,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, kb_id: str, documents: List[Document]) -> None:
        collection = self._collection(kb_id)
        texts = [doc.text for doc in documents]
        embeddings = self._embed(texts)
        ids = [f"{kb_id}_{doc.metadata['source']}_{doc.metadata['chunk_index']}" for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        t0 = time.perf_counter()
        collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
        log.debug("Upserted %d documents into kb_id=%s in %.0fms",
                  len(documents), kb_id, (time.perf_counter() - t0) * 1000)

    def similarity_search(self, kb_id: str, query: str, top_k: int = 5) -> List[SearchResult]:
        collection = self._collection(kb_id)
        query_embedding = self._embed([query])[0]

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        for text, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            search_results.append(
                SearchResult(
                    text=text,
                    metadata=metadata,
                    score=1 - distance,  # cosine similarity: 1 - distance
                )
            )
        return search_results

    def delete_kb(self, kb_id: str) -> None:
        try:
            self._client.delete_collection(kb_id)
        except Exception:
            pass  # collection may not exist

    def get_kb_info(self, kb_id: str) -> dict:
        try:
            collection = self._client.get_collection(kb_id)
            count = collection.count()
            # get unique sources from metadata
            if count > 0:
                all_items = collection.get(include=["metadatas"])
                sources = {m.get("source", "unknown") for m in all_items["metadatas"]}
            else:
                sources = set()
            return {"chunk_count": count, "document_count": len(sources)}
        except Exception:
            return {"chunk_count": 0, "document_count": 0}

    def list_kbs(self) -> List[str]:
        return [col.name for col in self._client.list_collections()]
