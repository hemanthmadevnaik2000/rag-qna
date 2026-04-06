from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class KBCreateResponse(BaseModel):
    kb_id: str
    message: str


class KBUploadResponse(BaseModel):
    kb_id: str
    filename: str
    chunks_added: int
    message: str


class KBInfoResponse(BaseModel):
    kb_id: str
    document_count: int
    chunk_count: int


class KBDeleteResponse(BaseModel):
    kb_id: str
    message: str


class KBListResponse(BaseModel):
    knowledge_bases: list[str]
