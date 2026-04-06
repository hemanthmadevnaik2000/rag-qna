from contextlib import asynccontextmanager

from fastapi import FastAPI
from app.api.routes import kb, agent
from app.core.config import settings
from app.core.logging import configure_logging, get_logger

configure_logging()
log = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    log.info("Starting %s (debug=%s, llm=%s, vector_store=%s)",
             settings.app_name, settings.debug, settings.llm_provider, settings.vector_store_type)
    yield
    log.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    description="RAG API — ingest documents into a knowledge base and query them with an AI agent.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(kb.router)
app.include_router(agent.router)


@app.get("/", tags=["Health"])
def health():
    return {"status": "ok", "app": settings.app_name}
