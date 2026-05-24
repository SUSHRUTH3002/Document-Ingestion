# Multimodal Document Ingestion, Parsing & Orchestration System

A production-ready, end-to-end system for ingesting, validating, parsing, and querying content from **PDFs**, **Word Documents** (`.docx`), and **Images** (`.png`, `.jpg`). It dynamically manages LLM context limits using a local Ephemeral RAG pipeline and exposes both a **FastAPI** backend and a **Streamlit** frontend.

---

## Architecture

```
┌─────────────────────────┐
│   Frontend UI (Streamlit)│
└────────────┬────────────┘
             │
             ▼ (Multipart Form Upload & Query)
┌─────────────────────────┐
│   FastAPI Gateway Layer  │
└────────────┬────────────┘
             │
   ┌─────────┴──────────┐
   ▼                     ▼
┌──────────┐   ┌─────────────────┐
│  MinIO   │   │ Core Orchestrator│
│ Storage  │   └────────┬────────┘
└──────────┘            │
                        ▼ (Mime-Type Detective)
              ┌─────────┴─────────┐
              ▼                    ▼
   ┌───────────────┐    ┌───────────────┐
   │  TEXT ENGINE   │    │ VISION/OCR    │
   │ • DOCX        │    │ • Scanned PDF │
   │ • Native PDF  │    │ • Image OCR   │
   └───────┬───────┘    └───────┬───────┘
           └─────────┬──────────┘
                     ▼ (Unified Markdown)
          ┌─────────────────────┐
          │ Context Router      │
          │ (Token Management)  │
          └─────────┬───────────┘
                    │
          ┌─────────┴──────────┐
          ▼                     ▼
  ┌──────────────┐    ┌──────────────────┐
  │   Direct     │    │ Ephemeral RAG    │
  │  Injection   │    │ • Chunk          │
  │ (< 10k tok)  │    │ • Embed          │
  └──────────────┘    │ • Retrieve       │
                      └──────────────────┘
                              │
                              ▼
                     ┌──────────────┐
                     │   LiteLLM    │
                     │  (Any LLM)   │
                     └──────────────┘
```

---

## Project Structure

```
document-ingestion/
├── docker-compose.yml         # MinIO service
├── requirements.txt           # Python dependencies
├── .env.example               # Environment template
├── .env                       # Your local config (create from .env.example)
├── run.py                     # FastAPI entry point
│
├── app/
│   ├── __init__.py
│   ├── main.py                # FastAPI app factory
│   ├── config.py              # Pydantic settings
│   ├── exceptions.py          # Custom exception hierarchy
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py         # Request/response Pydantic models
│   │
│   ├── validation/
│   │   ├── __init__.py
│   │   └── file_validator.py  # Magic-number validation + size checks
│   │
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── minio_client.py    # MinIO client (+ local FS fallback)
│   │   └── cleanup.py         # Temp file context manager
│   │
│   ├── parsers/
│   │   ├── __init__.py
│   │   ├── base.py            # Abstract BaseParser
│   │   ├── docx_parser.py     # Word document parser
│   │   ├── pdf_parser.py      # Native PDF parser
│   │   ├── ocr_parser.py      # OCR/Vision parser (+ mock fallback)
│   │   └── router.py          # Mime-type detective / parser router
│   │
│   ├── context/
│   │   ├── __init__.py
│   │   ├── token_manager.py   # tiktoken token counting
│   │   ├── text_splitter.py   # Recursive character text splitter
│   │   ├── embeddings.py      # Embedding service (local + API + mock)
│   │   ├── vector_store.py    # In-memory NumPy vector store
│   │   └── rag_pipeline.py    # Context router (direct vs. RAG)
│   │
│   ├── llm/
│   │   ├── __init__.py
│   │   └── llm_service.py     # LiteLLM integration (+ mock fallback)
│   │
│   ├── orchestrator/
│   │   ├── __init__.py
│   │   └── core.py            # Core pipeline orchestrator
│   │
│   └── api/
│       ├── __init__.py
│       ├── dependencies.py    # FastAPI DI
│       └── routes.py          # API endpoints
│
└── frontend/
    └── app.py                 # Streamlit UI
```

---

## Quick Start

### Prerequisites

- **Python 3.11+**
- **Docker & Docker Compose** (for MinIO — optional, has local fallback)

### 1. Clone & Install

```bash
cd "document ingestion"

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Linux/Mac)
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy the template
cp .env.example .env

# Edit .env and set your LLM API key (optional — mock works without it)
```

### 3. Start MinIO (Optional)

```bash
docker-compose up -d
```

> MinIO console available at http://localhost:9001 (user: `minioadmin`, pass: `minioadmin`)
>
> If MinIO is not running, the system automatically falls back to local filesystem storage.

### 4. Start the Backend

```bash
python run.py
```

> API available at http://localhost:8000
> Swagger docs at http://localhost:8000/docs

### 5. Start the Frontend

```bash
streamlit run frontend/app.py
```

> UI available at http://localhost:8501

---

## External Dependencies & API Keys

### Required (installed via pip)

| Package | Purpose |
|---------|---------|
| `fastapi` + `uvicorn` | Web framework & ASGI server |
| `python-multipart` | Multipart form file uploads |
| `pypdf` | Native PDF text extraction |
| `pdfplumber` | Layout-aware PDF extraction + page rendering |
| `python-docx` | Word document (.docx) parsing |
| `pytesseract` | OCR text extraction (optional) |
| `Pillow` | Image processing |
| `tiktoken` | Token counting (cl100k_base) |
| `sentence-transformers` | Local embedding model |
| `numpy` | Vector operations |
| `litellm` | Unified LLM API gateway |
| `minio` | S3-compatible storage client |
| `streamlit` | Frontend UI |
| `pydantic-settings` | Configuration management |

### Optional External Tools

| Tool | Purpose | Required? |
|------|---------|-----------|
| **Tesseract OCR** | Real OCR for scanned PDFs and images | No — mock fallback provided |
| **MinIO** (Docker) | Object storage | No — local FS fallback provided |
| **LLM API Key** | Real LLM responses | No — mock response provided |

### LLM Configuration (via LiteLLM)

Set `LLM_MODEL` in `.env` and the corresponding API key:

| Provider | Model Example | API Key Variable |
|----------|--------------|-----------------|
| OpenAI | `gpt-4o-mini` | `OPENAI_API_KEY` |
| Anthropic | `claude-3-5-sonnet-20241022` | `ANTHROPIC_API_KEY` |
| Google Gemini | `gemini/gemini-1.5-flash` | `GEMINI_API_KEY` |
| Azure OpenAI | `azure/gpt-4o-mini` | `AZURE_API_KEY` + `AZURE_API_BASE` |
| Ollama (local) | `ollama/llama3` | None (runs locally) |

> **LiteLLM supports 100+ providers.** See [LiteLLM docs](https://docs.litellm.ai/docs/providers) for the full list.

---

## Module-by-Module Explanation

### `app/config.py` — Settings
Loads all configuration from environment variables using `pydantic-settings`. Provides sensible defaults for local development.

### `app/exceptions.py` — Error Hierarchy
Structured exception classes (`InvalidFileException`, `PasswordProtectedPDFException`, `ParsingException`, etc.) that map cleanly to HTTP status codes.

### `app/validation/file_validator.py` — Magic Number Validation
Validates uploaded files by reading binary file signatures (magic numbers) — not just trusting extensions. Enforces the 50MB size limit.

### `app/storage/minio_client.py` — Object Storage
MinIO-backed storage with automatic local filesystem fallback. Handles upload, download, delete, and temp file management.

### `app/storage/cleanup.py` — Temp File Lifecycle
Context manager that guarantees temp files are deleted after parsing, preventing disk leaks.

### `app/parsers/base.py` — Abstract Parser
Defines the `BaseParser` interface and `ParseResult` data class that all parsers implement.

### `app/parsers/docx_parser.py` — Word Document Parser
Uses `python-docx` to extract paragraphs and converts tables to Markdown format (`| Col1 | Col2 |`).

### `app/parsers/pdf_parser.py` — Native PDF Parser
Uses `pypdf` (fast) with `pdfplumber` fallback (layout-aware). Detects password-protected PDFs and scanned PDFs (zero text).

### `app/parsers/ocr_parser.py` — OCR/Vision Parser
Uses `pytesseract` for real OCR when Tesseract is installed. Provides a mock fallback that returns placeholder text for development without Tesseract.

### `app/parsers/router.py` — Parser Router
The "Mime-Type Detective" — routes files to the correct parser. Handles the edge case where a PDF appears digital but has no extractable text (re-routes to OCR).

### `app/context/token_manager.py` — Token Counting
Uses `tiktoken` with `cl100k_base` encoding for precise token measurement. Determines whether text fits the context window (default: 10,000 tokens).

### `app/context/text_splitter.py` — Recursive Text Splitter
Implements `RecursiveCharacterTextSplitter` with configurable chunk size (1000) and overlap (200). Uses a hierarchy of separators: `\n\n` → `\n` → `. ` → ` ` → hard split.

### `app/context/embeddings.py` — Embedding Service
Three-tier fallback: (1) Local `sentence-transformers` (all-MiniLM-L6-v2), (2) LiteLLM embedding API, (3) Deterministic mock embeddings. Works out-of-the-box with zero configuration.

### `app/context/vector_store.py` — In-Memory Vector Store
Ephemeral NumPy-based vector store with cosine similarity search. Created per-request, no persistence needed.

### `app/context/rag_pipeline.py` — Context Router
The decision engine: if text < 10k tokens → direct injection; if ≥ 10k tokens → chunk → embed → retrieve top-3 → inject.

### `app/llm/llm_service.py` — LLM Service
Unified LLM access via `litellm`. Builds structured prompts and falls back to a descriptive mock response when no API key is configured.

### `app/orchestrator/core.py` — Core Orchestrator
Ties everything together: validate → store → parse → route context → query LLM → return answer. Single entry point for the full pipeline.

### `app/api/routes.py` — API Endpoints
Three endpoints: `POST /api/upload` (validate + store), `POST /api/query` (full pipeline), `GET /api/health` (status check).

### `frontend/app.py` — Streamlit UI
Interactive file upload with drag-and-drop, query input, real-time processing feedback, and detailed metadata display.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check with MinIO status |
| `POST` | `/api/upload` | Upload & validate a document |
| `POST` | `/api/query` | Upload + parse + query (full pipeline) |
| `GET` | `/docs` | Swagger UI |
| `GET` | `/redoc` | ReDoc documentation |

### Example: Full Pipeline Query

```bash
curl -X POST http://localhost:8000/api/query \
  -F "file=@document.pdf" \
  -F "query=What are the main findings?"
```

---

## Use Cases

1. **Document Q&A** — Upload any supported document and ask natural language questions
2. **PDF Text Extraction** — Extract and structure text from native PDFs with page boundaries
3. **Scanned Document Processing** — OCR scanned PDFs and images into searchable text
4. **Word Document Analysis** — Parse .docx files including tables in Markdown format
5. **Large Document Handling** — Automatic RAG chunking for documents exceeding the context window
6. **Multi-Provider LLM** — Switch between OpenAI, Anthropic, Gemini, Azure, or local models
7. **Batch Document Validation** — Validate file types using magic-number detection before processing

---

## Error Handling

| Error | HTTP Code | Trigger |
|-------|-----------|---------|
| Invalid file type | 422 | Extension/magic mismatch or unsupported type |
| File too large | 413 | Exceeds 50MB limit |
| Password-protected PDF | 422 | Encrypted PDF detected |
| Corrupt/malformed file | 422 | Parser cannot read the file |
| LLM failure | 500 | API timeout or error (falls back to mock) |
| Storage failure | 500 | MinIO/FS error (falls back to local) |

---

## Configuration Reference

All settings via environment variables or `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `MINIO_ENDPOINT` | `localhost:9000` | MinIO server address |
| `MINIO_ACCESS_KEY` | `minioadmin` | MinIO access key |
| `MINIO_SECRET_KEY` | `minioadmin` | MinIO secret key |
| `MINIO_BUCKET_NAME` | `document-ingestion` | Storage bucket |
| `LLM_MODEL` | `gpt-4o-mini` | LiteLLM model identifier |
| `OPENAI_API_KEY` | — | OpenAI API key |
| `ANTHROPIC_API_KEY` | — | Anthropic API key |
| `MAX_FILE_SIZE_MB` | `50` | Upload size limit |
| `CONTEXT_WINDOW_TOKENS` | `10000` | Token threshold for RAG |
| `CHUNK_SIZE` | `1000` | Text splitter chunk size |
| `CHUNK_OVERLAP` | `200` | Chunk overlap |
| `TOP_K_CHUNKS` | `3` | RAG retrieval count |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## License

MIT
