from pydantic_settings import BaseSettings
from typing import Literal


class Settings(BaseSettings):
    # App
    app_name: str = "RAG API"
    debug: bool = False

    # Vector Store
    vector_store_type: str = "chroma"
    chroma_persist_dir: str = "./chroma_db"

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"  # sentence-transformers model

    # Chunking
    chunk_size: int = 500
    chunk_overlap: int = 50

    # LLM
    llm_provider: Literal["openai", "anthropic"] = "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-6"

    # RAG
    retrieval_top_k: int = 5

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
