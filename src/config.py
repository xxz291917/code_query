from pathlib import Path

from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # Git repos storage
    repos_dir: str = str(PROJECT_ROOT / "repos")

    # Model cache
    model_cache_dir: str = str(PROJECT_ROOT / "models")

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6335
    qdrant_collection: str = "code_rag"

    # Embedding models
    dense_model: str = "intfloat/multilingual-e5-large"
    dense_dim: int = 1024
    sparse_model: str = "Qdrant/bm42-all-minilm-l6-v2-attentions"
    reranker_model: str = "jinaai/jina-reranker-v2-base-multilingual"

    # Chunking
    max_function_lines: int = 100
    large_function_lines: int = 300

    # Retrieval
    search_top_k: int = 20
    rerank_top_k: int = 5

    # Sync
    sync_state_file: str = str(PROJECT_ROOT / "data" / "sync_state.json")

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8001

    # Git
    git_token: str = ""

    # Webhook
    webhook_secret: str = ""

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
