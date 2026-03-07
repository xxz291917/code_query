"""MCP server: exposes Code RAG search as MCP tools via Streamable HTTP.

Lightweight — no model loading. Calls the FastAPI server over HTTP.
Env vars: API_BASE_URL, API_KEY (shared for backend API and MCP auth).
"""

import os

import httpx
import uvicorn
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from mcp.server.fastmcp import FastMCP

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8001")
API_KEY = os.environ.get("API_KEY", "")

MCP_HOST = os.environ.get("MCP_HOST", "0.0.0.0")
MCP_PORT = int(os.environ.get("MCP_PORT", "8951"))

mcp = FastMCP(
    "Code RAG",
    instructions=(
        "Search the company codebase using semantic code search. "
        "Use search_code to find relevant functions, classes, and code snippets. "
        "Use get_function to retrieve a specific function or method by name. "
        "Use get_file_structure to browse the class/function layout of a file."
    ),
    host=MCP_HOST,
    port=MCP_PORT,
)

_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        headers = {"Content-Type": "application/json"}
        if API_KEY:
            headers["Authorization"] = f"Bearer {API_KEY}"
        _client = httpx.AsyncClient(base_url=API_BASE_URL, headers=headers, timeout=30)
    return _client


async def _api_post(path: str, body: dict) -> dict:
    """Call the REST API and return the response dict."""
    try:
        resp = await _get_client().post(path, json=body)
        resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        return {"error": f"API returned {e.response.status_code}: {e.response.text}"}
    except httpx.RequestError as e:
        return {"error": f"API request failed: {e}"}
    return resp.json()


@mcp.tool()
async def search_code(
    query: str,
    repo: str | None = None,
    language: str | None = None,
    top_k: int = 5,
) -> list[dict]:
    """Search the codebase using semantic + keyword hybrid search with reranking.

    Args:
        query: Natural language or code query describing what you're looking for.
        repo: Filter by repository name (e.g. "realagent-phpserver"). Leave empty to search all.
        language: Filter by language: py, go, java, js, ts, php, etc.
        top_k: Number of results to return (1-20, default 5).
    """
    top_k = max(1, min(top_k, 20))
    body: dict = {"query": query, "top_k": top_k}
    if repo:
        body["repo"] = repo
    if language:
        body["language"] = language
    data = await _api_post("/tools/search_code", body)
    if "error" in data:
        return [data]
    return [
        {
            "symbol_name": r.get("symbol_name", ""),
            "signature": r.get("signature", ""),
            "file_path": r.get("file_path", ""),
            "repo": r.get("repo", ""),
            "language": r.get("language", ""),
            "score": r.get("score", 0),
            "text": r.get("text", ""),
        }
        for r in data.get("results", [])
    ]


@mcp.tool()
async def get_function(
    symbol_name: str,
    repo: str | None = None,
) -> list[dict]:
    """Retrieve a function, method, or class body by exact symbol name.

    Args:
        symbol_name: Exact name of the function, method, or class to retrieve.
        repo: Optionally filter by repository name.
    """
    body: dict = {"symbol_name": symbol_name}
    if repo:
        body["repo"] = repo
    data = await _api_post("/tools/get_function", body)
    if "error" in data:
        return [data]
    return [
        {
            "symbol_name": r.get("symbol_name", ""),
            "chunk_type": r.get("chunk_type", ""),
            "signature": r.get("signature", ""),
            "file_path": r.get("file_path", ""),
            "text": r.get("text", ""),
        }
        for r in data.get("results", [])
    ]


@mcp.tool()
async def get_file_structure(
    file_path: str,
    repo: str | None = None,
) -> list[dict]:
    """Get the class and function layout of a source file (no function bodies).

    Args:
        file_path: Path to the file within the repository (e.g. "src/api/app.py").
        repo: Optionally filter by repository name.
    """
    body: dict = {"file_path": file_path}
    if repo:
        body["repo"] = repo
    data = await _api_post("/tools/get_file_structure", body)
    if "error" in data:
        return [data]
    return [
        {
            "symbol_name": r.get("symbol_name", ""),
            "chunk_type": r.get("chunk_type", ""),
            "signature": r.get("signature", ""),
            "start_line": r.get("start_line", 0),
            "end_line": r.get("end_line", 0),
        }
        for r in data.get("symbols", [])
    ]


class BearerAuthMiddleware(BaseHTTPMiddleware):
    """Simple bearer token auth middleware for MCP server."""

    async def dispatch(self, request: Request, call_next):
        if not API_KEY:
            return await call_next(request)
        auth = request.headers.get("Authorization", "")
        if auth == f"Bearer {API_KEY}":
            return await call_next(request)
        return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key"})


if __name__ == "__main__":
    app = mcp.streamable_http_app()
    app.add_middleware(BearerAuthMiddleware)
    uvicorn.run(app, host=MCP_HOST, port=MCP_PORT)
