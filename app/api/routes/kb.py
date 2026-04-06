import uuid
import tempfile
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.models.kb import (
    KBCreateResponse,
    KBUploadResponse,
    KBInfoResponse,
    KBDeleteResponse,
    KBListResponse,
)
from app.services.document_processor import extract_text
from app.services.chunker import chunk_text
from app.services.vector_store.base import Document
from app.services.vector_store.factory import get_vector_store
from app.core.config import settings
from app.core.logging import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/kb", tags=["Knowledge Base"])

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".json", ".html", ".htm", ".txt"}


@router.post("/", response_model=KBCreateResponse)
def create_kb():
    """Create a new empty knowledge base and return its ID."""
    kb_id = str(uuid.uuid4())
    get_vector_store()._collection(kb_id)  # type: ignore[attr-defined]
    log.info("Created knowledge base kb_id=%s", kb_id)
    return KBCreateResponse(kb_id=kb_id, message="Knowledge base created.")


@router.post("/{kb_id}/upload", response_model=KBUploadResponse)
async def upload_document(kb_id: str, file: UploadFile = File(...)):
    """Upload a document to an existing knowledge base."""
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    # Save to a temp file so parsers can work with a real path
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    log.info("Uploading file='%s' to kb_id=%s (size=%d bytes)", file.filename, kb_id, len(content))

    try:
        text = extract_text(tmp_path, file.filename)
    except Exception as e:
        log.error("Text extraction failed for file='%s': %s", file.filename, e)
        raise HTTPException(status_code=422, detail=f"Failed to extract text: {e}")
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        log.warning("No text content extracted from file='%s'", file.filename)
        raise HTTPException(status_code=422, detail="No text content could be extracted from the file.")

    documents = [
        Document(
            text=chunk,
            metadata={"source": file.filename, "chunk_index": i},
        )
        for i, chunk in enumerate(chunks)
    ]

    get_vector_store().add_documents(kb_id, documents)
    log.info("Indexed %d chunks from file='%s' into kb_id=%s", len(chunks), file.filename, kb_id)

    return KBUploadResponse(
        kb_id=kb_id,
        filename=file.filename,
        chunks_added=len(chunks),
        message=f"Successfully added {len(chunks)} chunks from '{file.filename}'.",
    )


@router.get("/", response_model=KBListResponse)
def list_kbs():
    """List all knowledge base IDs."""
    return KBListResponse(knowledge_bases=get_vector_store().list_kbs())


@router.get("/{kb_id}", response_model=KBInfoResponse)
def get_kb_info(kb_id: str):
    """Get info about a specific knowledge base."""
    info = get_vector_store().get_kb_info(kb_id)
    return KBInfoResponse(kb_id=kb_id, **info)


@router.delete("/{kb_id}", response_model=KBDeleteResponse)
def delete_kb(kb_id: str):
    """Delete a knowledge base and all its documents."""
    get_vector_store().delete_kb(kb_id)
    log.info("Deleted knowledge base kb_id=%s", kb_id)
    return KBDeleteResponse(kb_id=kb_id, message="Knowledge base deleted.")
