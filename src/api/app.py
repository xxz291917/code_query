"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.routes_search import router as search_router
from src.api.routes_tools import router as tools_router
from src.git.sync import CodeSyncer
from src.git.webhook import router as webhook_router
from src.git.webhook import set_sync_callback
from src.indexing.qdrant_store import QdrantStore
from src.retrieval.hybrid_search import HybridSearcher

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    logger.info("Loading models and connecting to Qdrant...")
    store = QdrantStore()
    store.ensure_collection()
    searcher = HybridSearcher(store)
    app.state.searcher = searcher
    app.state.store = store
    logger.info(f"Ready. Qdrant has {store.count()} points.")

    def _webhook_sync(repo_url: str, branch: str = "main"):
        import threading

        def _run():
            try:
                syncer = CodeSyncer()
                syncer.sync_repo(repo_url, branch=branch)
            except Exception:
                logger.exception(f"Webhook sync failed for {repo_url}")

        threading.Thread(target=_run, daemon=True).start()
        logger.info(f"Webhook triggered sync for {repo_url} ({branch})")

    set_sync_callback(_webhook_sync)

    yield


app = FastAPI(
    title="Code RAG Service",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(search_router, prefix="", tags=["search"])
app.include_router(tools_router, prefix="", tags=["tools"])
app.include_router(webhook_router, prefix="", tags=["webhook"])


@app.get("/health")
def health():
    return {"status": "ok", "points": app.state.store.count()}
