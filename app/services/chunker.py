from typing import List

from app.core.logging import get_logger

log = get_logger(__name__)


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    """
    Split text into overlapping chunks by word boundaries.
    chunk_size and chunk_overlap are measured in characters.
    """
    if not text.strip():
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size

        if end >= text_len:
            chunks.append(text[start:].strip())
            break

        # Walk back to the nearest whitespace so we don't cut mid-word
        boundary = text.rfind(" ", start, end)
        if boundary == -1 or boundary <= start:
            boundary = end  # no whitespace found, hard cut

        chunk = text[start:boundary].strip()
        if chunk:
            chunks.append(chunk)

        next_start = boundary - chunk_overlap
        start = next_start if next_start > start else boundary

    result = [c for c in chunks if c]
    log.debug("Chunked %d chars → %d chunks (size=%d, overlap=%d)",
              len(text), len(result), chunk_size, chunk_overlap)
    return result
