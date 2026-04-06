# RAG Q&A System

A Retrieval-Augmented Generation (RAG) API that lets you create knowledge bases from documents and query them with natural language questions. Built with FastAPI, ChromaDB, and support for both OpenAI and Anthropic LLMs.

## Features

- Create isolated knowledge bases (each gets a unique ID)
- Upload documents in PDF, DOCX, JSON, HTML, and TXT formats
- Automatic text extraction, chunking, and embedding
- Query any knowledge base with natural language
- Answers include source chunk attribution
- Pluggable LLM backends (OpenAI / Anthropic)

## Architecture

```
Document Upload → Text Extraction → Chunking → Embedding → ChromaDB
                                                               ↓
Question → Embedding → Similarity Search → Top-K Chunks → LLM → Answer
```

## Prerequisites

- Python 3.8+
- An OpenAI or Anthropic API key

## Setup

```bash
# 1. Clone and enter the repo
git clone <repo-url>
cd rag-qna

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env and add your API keys
```

## Configuration

Edit `.env` to configure the system:

```env
# LLM Provider — choose 'openai' or 'anthropic'
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-sonnet-4-6

# Vector Store
VECTOR_STORE_TYPE=chroma
CHROMA_PERSIST_DIR=./chroma_db

# Embeddings (SentenceTransformers model)
EMBEDDING_MODEL=all-MiniLM-L6-v2

# Chunking
CHUNK_SIZE=500
CHUNK_OVERLAP=50

# Retrieval
RETRIEVAL_TOP_K=5

# App
DEBUG=false
```

## Running the Server

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`.

Interactive docs: `http://localhost:8000/docs`

## API Usage

### 1. Create a Knowledge Base

```bash
curl -X POST http://localhost:8000/kb/
```

```json
{ "kb_id": "3f7a1b2c-...", "message": "Knowledge base created." }
```

### 2. Upload a Document

```bash
curl -X POST http://localhost:8000/kb/{kb_id}/upload \
  -F "file=@report.pdf"
```

### 3. Query the Knowledge Base

```bash
curl -X POST http://localhost:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"kb_id": "3f7a1b2c-...", "question": "What are the key findings?"}'
```

```json
{
  "answer": "The key findings include...",
  "sources": [...],
  "llm_provider": "openai",
  "model": "gpt-4o-mini"
}
```

### Other Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/kb/` | List all knowledge bases |
| `GET` | `/kb/{kb_id}` | Get KB info (document and chunk counts) |
| `DELETE` | `/kb/{kb_id}` | Delete a knowledge base |
| `GET` | `/health` | Health check |

## Project Structure

```
rag-qna/
├── app/
│   ├── main.py                  # FastAPI app entry point
│   ├── core/
│   │   ├── config.py            # Settings (Pydantic)
│   │   └── logging.py           # Logging setup
│   ├── api/routes/
│   │   ├── kb.py                # Knowledge base endpoints
│   │   └── agent.py             # Chat/RAG endpoint
│   ├── models/
│   │   ├── chat.py              # Chat request/response models
│   │   └── kb.py                # Knowledge base models
│   └── services/
│       ├── document_processor.py # Multi-format text extraction
│       ├── chunker.py            # Text chunking with overlap
│       ├── rag_agent.py          # RAG pipeline orchestration
│       ├── llm/                  # LLM provider abstraction
│       │   ├── base.py
│       │   ├── factory.py
│       │   ├── openai_llm.py
│       │   └── anthropic_llm.py
│       └── vector_store/         # Vector store abstraction
│           ├── base.py
│           ├── factory.py
│           └── chroma.py
├── chroma_db/                    # ChromaDB persistence (auto-created)
├── .env.example
└── requirements.txt
```

## Extending the System

- **Add a new LLM provider:** Implement `BaseLLM` in `app/services/llm/` and register it in `factory.py`.
- **Add a new vector store:** Implement `BaseVectorStore` in `app/services/vector_store/` and register it in `factory.py`.
- **Add a new document format:** Add an extractor in `app/services/document_processor.py`.
