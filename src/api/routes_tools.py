"""Specialized tool endpoints for AI Agent function calling.

Implements the Agent interface from the design doc:
- search_code: semantic search with repo/language filter
- get_function: exact symbol lookup
- get_file_structure: file-level class/function listing
- get_recent_changes: recently modified functions (TODO: phase 2)
"""

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

router = APIRouter()


# --- search_code ---

class SearchCodeRequest(BaseModel):
    query: str
    repo: str | None = None
    language: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class CodeResult(BaseModel):
    symbol_name: str
    text: str
    file_path: str
    repo: str
    language: str
    signature: str
    score: float


class SearchCodeResponse(BaseModel):
    results: list[CodeResult]


@router.post("/tools/search_code", response_model=SearchCodeResponse)
def search_code(req: SearchCodeRequest, request: Request):
    """Semantic code search with optional repo/language filter."""
    searcher = request.app.state.searcher
    results = searcher.search(
        query=req.query, top_k=req.top_k, repo=req.repo, language=req.language
    )
    return SearchCodeResponse(
        results=[
            CodeResult(
                symbol_name=r.get("metadata", {}).get("symbol_name", ""),
                text=r["text"],
                file_path=r.get("metadata", {}).get("file_path", ""),
                repo=r.get("metadata", {}).get("repo", ""),
                language=r.get("metadata", {}).get("language", ""),
                signature=r.get("metadata", {}).get("signature", ""),
                score=r.get("rerank_score", r.get("score", 0)),
            )
            for r in results
        ]
    )


# --- get_function ---

class GetFunctionRequest(BaseModel):
    symbol_name: str
    repo: str | None = None


class FunctionResult(BaseModel):
    symbol_name: str
    text: str
    file_path: str
    signature: str
    chunk_type: str


class GetFunctionResponse(BaseModel):
    results: list[FunctionResult]


@router.post("/tools/get_function", response_model=GetFunctionResponse)
def get_function(req: GetFunctionRequest, request: Request):
    """Get function body by exact symbol name."""
    store = request.app.state.store
    results = store.get_by_symbol(req.symbol_name, repo=req.repo)
    return GetFunctionResponse(
        results=[
            FunctionResult(
                symbol_name=r.get("metadata", {}).get("symbol_name", ""),
                text=r["text"],
                file_path=r.get("metadata", {}).get("file_path", ""),
                signature=r.get("metadata", {}).get("signature", ""),
                chunk_type=r.get("metadata", {}).get("chunk_type", ""),
            )
            for r in results
        ]
    )


# --- get_file_structure ---

class FileStructureRequest(BaseModel):
    file_path: str
    repo: str | None = None


class SymbolInfo(BaseModel):
    symbol_name: str
    chunk_type: str
    signature: str
    start_line: int
    end_line: int


class FileStructureResponse(BaseModel):
    symbols: list[SymbolInfo]


@router.post("/tools/get_file_structure", response_model=FileStructureResponse)
def get_file_structure(req: FileStructureRequest, request: Request):
    """Get the class/function listing of a file (no bodies)."""
    store = request.app.state.store
    results = store.get_file_structure(req.file_path, repo=req.repo)
    return FileStructureResponse(
        symbols=[
            SymbolInfo(
                symbol_name=r["symbol_name"],
                chunk_type=r["chunk_type"],
                signature=r["signature"],
                start_line=r["start_line"],
                end_line=r["end_line"],
            )
            for r in results
            if r["chunk_type"] in ("function", "class", "method")
        ]
    )
