# CLAUDE.md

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

# Run API server
uvicorn src.api.app:app --reload --port 8001

# Lint
ruff check src/ scripts/
ruff format src/ scripts/
```

## Architecture

Four-layer pipeline: **Git sync -> AST parsing & chunking -> Indexing -> Retrieval -> API**

**Data flow:** Git repos -> `RepoManager` (clone/pull/diff) -> `ASTParser` (Tree-sitter: functions, classes, methods, imports) -> `chunker` (size-based splitting with signature anchors) -> `Embedder` (FastEmbed: multilingual-e5-large dense 1024d + BM42 sparse) -> `QdrantStore` (dual-vector upsert with deterministic UUIDs)

**Search flow:** Query -> `HybridSearcher` encodes query with both models -> parallel dense + sparse search in Qdrant -> RRF fusion -> CrossEncoder rerank -> top-K results

**Key design decisions:**
- AST-aware chunking via Tree-sitter: functions/classes as atomic units, no mid-function splits
- Large functions (>100 lines) get split with signature anchors; very large (>300) get signature+docstring chunk
- Import statements indexed separately for context expansion
- `chunk_id = "{repo}:{file_path}:{symbol_name}#{index}"` with UUID5 for idempotent upserts
- Incremental sync: track last commit per repo, only re-index changed files
- Metadata: repo, file_path, language, chunk_type, symbol_name, signature, git commit info

## Configuration

All config via env vars or `.env`, managed by `src/config.py` (pydantic-settings). Key vars: `QDRANT_HOST`, `QDRANT_PORT`, `DENSE_MODEL`, `SPARSE_MODEL`, `RERANKER_MODEL`, `WEBHOOK_SECRET`.

## Conventions

- Python >=3.11, ruff for linting (line-length 100)
- Imports use `src.` prefix (e.g., `from src.config import settings`)
- API port 8001 (notion_query uses 8000)
