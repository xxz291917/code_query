# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Code RAG service: syncs multi-repo codebases into Qdrant vector database with AST-aware chunking (Tree-sitter) and exposes hybrid search (dense + sparse + reranker) via FastAPI. Designed to serve AI agents.

## Commands

```bash
# Install
pip install -e .            # production deps
pip install -e ".[dev]"     # + pytest, httpx, ruff

# Qdrant (required for sync and API)
docker compose up -d qdrant

# Sync repos
python scripts/full_sync.py --repos https://github.com/org/repo1 --full    # full sync
python scripts/full_sync.py --repos https://github.com/org/repo1           # incremental
python scripts/full_sync.py --repos-file repos.txt                         # from file

# Run API server
uvicorn src.api.app:app --reload --port 8001

# Lint
ruff check src/ scripts/
ruff format src/ scripts/

# Tests (no tests exist yet; pytest is in dev deps)
pytest
```

## Architecture

Four-layer pipeline: **Git sync → AST parsing & chunking → Embedding & indexing → Retrieval API**

**Data flow:** Git repos → `RepoManager` (clone/pull/diff) → `ASTParser` (Tree-sitter) → `chunker` (size-based splitting with signature anchors) → `Embedder` (FastEmbed: multilingual-e5-large 1024d dense + BM42 sparse) → `QdrantStore` (dual-vector upsert with deterministic UUID5)

**Search flow:** Query → `HybridSearcher` encodes with both models → parallel dense + sparse search → RRF fusion (k=60) → CrossEncoder rerank (jina-reranker-v2-base-multilingual) → top-K results

**Key modules:**
- `src/git/sync.py` — `CodeSyncer` orchestrates the full pipeline; `SyncState` tracks last commit per repo in `data/sync_state.json`
- `src/git/repo_manager.py` — `RepoManager` handles clone/pull/diff, skips `node_modules`, `vendor`, `__pycache__`, etc.
- `src/parsing/ast_parser.py` — `ASTParser` extracts functions, classes, methods, imports via Tree-sitter
- `src/parsing/chunker.py` — `chunk_code()` applies splitting rules based on line count thresholds
- `src/indexing/embedder.py` — `Embedder` wraps FastEmbed for dense + sparse encoding
- `src/indexing/qdrant_store.py` — `QdrantStore` manages collection, upsert, search, and scroll queries
- `src/retrieval/hybrid_search.py` — `HybridSearcher` does dual retrieval + RRF + rerank
- `src/api/app.py` — FastAPI app with lifespan that loads models and connects to Qdrant
- `src/utils/fault_tolerance.py` — `CircuitBreaker` and `RetryPolicy` utilities

**Key design decisions:**
- AST-aware chunking: functions/classes as atomic units, no mid-function splits
- Large functions (>100 lines) split with signature anchors; very large (>300) get signature+docstring chunk + body parts
- Import statements indexed separately per file
- `chunk_id = "{repo}:{file_path}:{symbol_name}#{index}"` with UUID5 for idempotent upserts
- Incremental sync: only re-index changed files since last commit; deletes old chunks per-file before re-inserting
- Qdrant payload indexes on: `repo`, `file_path`, `language`, `chunk_type`, `symbol_name`

**Supported languages:** Python, Go, Java, JavaScript, JSX, TypeScript, TSX (extensions: `.py`, `.go`, `.java`, `.js`, `.jsx`, `.ts`, `.tsx`)

## API Endpoints

- `POST /search` — hybrid code search with optional `repo`/`language` filter, `rerank` toggle
- `POST /tools/search_code` — semantic search (agent-facing, structured response)
- `POST /tools/get_function` — exact symbol name lookup
- `POST /tools/get_file_structure` — file-level class/function listing
- `POST /webhook/github` — GitHub push webhook (triggers async sync)
- `GET /health` — health check with point count

## Configuration

All config via env vars or `.env`, managed by `src/config.py` (pydantic-settings `Settings` singleton). Key vars: `QDRANT_HOST`, `QDRANT_PORT`, `QDRANT_COLLECTION`, `DENSE_MODEL`, `SPARSE_MODEL`, `RERANKER_MODEL`, `WEBHOOK_SECRET`, `REPOS_DIR`, `MODEL_CACHE_DIR`.

## Docker & Ports

- Qdrant: host port **6335** → container port 6333 (gRPC: 6336 → 6334). Default `QDRANT_PORT=6335`.
- API: port **8001** (notion_query uses 8000)
- Data persisted to `./data/qdrant/` (Qdrant storage) and `./repos/` (cloned repos)
- Model cache: `./models/`

## Conventions

- Python >=3.11, ruff for linting (line-length 100, rules: E, F, I)
- Imports use `src.` prefix (e.g., `from src.config import settings`)
- Build system: hatchling
