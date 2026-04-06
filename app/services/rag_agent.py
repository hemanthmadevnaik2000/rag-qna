import time
from typing import List, Optional

from app.services.vector_store.base import SearchResult
from app.services.vector_store.factory import get_vector_store
from app.services.llm.base import Message
from app.services.llm.factory import get_llm
from app.core.config import settings
from app.core.logging import get_logger

log = get_logger(__name__)

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based strictly on the provided context.
If the answer is not found in the context, say so clearly — do not make up information.
Always be concise and accurate."""

CONTEXT_TEMPLATE = """Answer the question using only the context below.

Context:
{context}

Question: {question}"""


def answer_question(
    kb_id: str,
    question: str,
    llm_provider: Optional[str] = None,
    llm_model: Optional[str] = None,
    top_k: Optional[int] = None,
) -> dict:
    """
    Core RAG pipeline:
    1. Retrieve relevant chunks from the vector store.
    2. Build a prompt with the retrieved context.
    3. Call the LLM and return the answer + sources.
    """
    vector_store = get_vector_store()
    llm = get_llm(provider=llm_provider, model=llm_model)
    k = top_k or settings.retrieval_top_k

    log.debug("Retrieving top-%d chunks from kb_id=%s", k, kb_id)
    t0 = time.perf_counter()
    results: List[SearchResult] = vector_store.similarity_search(kb_id, question, top_k=k)
    retrieval_ms = (time.perf_counter() - t0) * 1000
    log.info("Retrieved %d chunks from kb_id=%s in %.0fms", len(results), kb_id, retrieval_ms)

    if not results:
        log.warning("No relevant chunks found in kb_id=%s for question=%r", kb_id, question[:120])
        return {
            "answer": "No relevant content found in the knowledge base.",
            "sources": [],
            "llm_provider": llm.provider,
            "llm_model": llm.model,
        }

    context = "\n\n---\n\n".join(r.text for r in results)
    prompt = CONTEXT_TEMPLATE.format(context=context, question=question)

    messages = [
        Message(role="system", content=SYSTEM_PROMPT),
        Message(role="user", content=prompt),
    ]

    log.debug("Calling LLM provider=%s model=%s", llm.provider, llm.model)
    t1 = time.perf_counter()
    answer = llm.chat(messages)
    llm_ms = (time.perf_counter() - t1) * 1000
    log.info("LLM responded in %.0fms (provider=%s, model=%s)", llm_ms, llm.provider, llm.model)

    sources = [
        {
            "text": r.text,
            "source": r.metadata.get("source", "unknown"),
            "chunk_index": r.metadata.get("chunk_index", 0),
        }
        for r in results
    ]

    return {
        "answer": answer,
        "sources": sources,
        "llm_provider": llm.provider,
        "llm_model": llm.model,
    }
