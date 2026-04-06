import json
from pathlib import Path
from typing import Union

from app.core.logging import get_logger

log = get_logger(__name__)


def extract_text(file_path: Union[str, Path], filename: str) -> str:
    """Extract plain text from a file based on its extension."""
    path = Path(file_path)
    ext = Path(filename).suffix.lower()

    extractors = {
        ".pdf": _extract_pdf,
        ".docx": _extract_docx,
        ".json": _extract_json,
        ".html": _extract_html,
        ".htm": _extract_html,
        ".txt": _extract_txt,
    }

    extractor = extractors.get(ext)
    if not extractor:
        raise ValueError(f"Unsupported file type: {ext}")

    log.debug("Extracting text from '%s' (type=%s)", filename, ext)
    text = extractor(path)
    log.debug("Extracted %d chars from '%s'", len(text), filename)
    return text


def _extract_pdf(path: Path) -> str:
    import pdfplumber

    text_parts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
    return "\n".join(text_parts)


def _extract_docx(path: Path) -> str:
    from docx import Document

    doc = Document(path)
    return "\n".join(para.text for para in doc.paragraphs if para.text.strip())


def _extract_json(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return _flatten_json(data)


def _flatten_json(obj, prefix: str = "") -> str:
    """Recursively flatten JSON into readable key: value lines."""
    lines = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            lines.append(_flatten_json(v, prefix=f"{prefix}{k}: " if prefix == "" else f"{prefix}.{k}: "))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            lines.append(_flatten_json(item, prefix=f"{prefix}[{i}] "))
    else:
        lines.append(f"{prefix}{obj}")
    return "\n".join(lines)


def _extract_html(path: Path) -> str:
    from bs4 import BeautifulSoup

    with open(path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


def _extract_txt(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
