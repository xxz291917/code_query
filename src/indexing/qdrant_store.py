"""Qdrant vector store for code chunks: dual-vector (dense + sparse) with rich metadata."""

import logging
import uuid

from qdrant_client import QdrantClient, models

from src.config import settings

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


class QdrantStore:
    def __init__(self):
        self.client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
        self.collection = settings.qdrant_collection

    def ensure_collection(self) -> None:
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection in collections:
            logger.info(f"Collection '{self.collection}' already exists")
            return

        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=settings.dense_dim,
                    distance=models.Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                ),
            },
        )
        # Payload indexes for filtered search
        for field_name in ("repo", "file_path", "language", "chunk_type", "symbol_name"):
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        logger.info(f"Created collection '{self.collection}' with dense + sparse vectors")

    def upsert_chunks(
        self,
        chunks: list[dict],
        dense_vectors: list[list[float]],
        sparse_vectors: list[dict],
    ) -> None:
        points = []
        for chunk, dense_vec, sparse_vec in zip(chunks, dense_vectors, sparse_vectors):
            point_id = _deterministic_uuid(chunk["chunk_id"])
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        DENSE_VECTOR_NAME: dense_vec,
                        SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=sparse_vec["indices"],
                            values=sparse_vec["values"],
                        ),
                    },
                    payload={
                        "chunk_id": chunk["chunk_id"],
                        "text": chunk["text"],
                        **chunk["metadata"],
                    },
                )
            )

        self.client.upsert(collection_name=self.collection, points=points)
        logger.info(f"Upserted {len(points)} points")

    def delete_by_repo_file(self, repo: str, file_path: str) -> None:
        """Delete all chunks for a specific file in a repo."""
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="repo", match=models.MatchValue(value=repo)
                        ),
                        models.FieldCondition(
                            key="file_path", match=models.MatchValue(value=file_path)
                        ),
                    ]
                )
            ),
        )

    def delete_by_repo(self, repo: str) -> None:
        """Delete all chunks for an entire repo."""
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="repo", match=models.MatchValue(value=repo)
                        ),
                    ]
                )
            ),
        )

    def search_dense(
        self,
        vector: list[float],
        top_k: int = 20,
        filters: dict | None = None,
    ) -> list[models.ScoredPoint]:
        query_filter = _build_filter(filters)
        return self.client.query_points(
            collection_name=self.collection,
            query=vector,
            using=DENSE_VECTOR_NAME,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        ).points

    def search_sparse(
        self,
        sparse_vector: dict,
        top_k: int = 20,
        filters: dict | None = None,
    ) -> list[models.ScoredPoint]:
        query_filter = _build_filter(filters)
        return self.client.query_points(
            collection_name=self.collection,
            query=models.SparseVector(
                indices=sparse_vector["indices"],
                values=sparse_vector["values"],
            ),
            using=SPARSE_VECTOR_NAME,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        ).points

    def get_by_symbol(self, symbol_name: str, repo: str | None = None) -> list[dict]:
        """Get chunks by exact symbol name."""
        must = [
            models.FieldCondition(
                key="symbol_name", match=models.MatchValue(value=symbol_name)
            )
        ]
        if repo:
            must.append(
                models.FieldCondition(key="repo", match=models.MatchValue(value=repo))
            )

        results = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=models.Filter(must=must),
            with_payload=True,
            limit=50,
        )[0]

        return [
            {"chunk_id": p.payload.get("chunk_id", ""), "text": p.payload.get("text", ""), "metadata": {k: v for k, v in p.payload.items() if k != "text"}}
            for p in results
        ]

    def get_file_structure(self, file_path: str, repo: str | None = None) -> list[dict]:
        """Get all chunks for a file (class/function listing)."""
        must = [
            models.FieldCondition(
                key="file_path", match=models.MatchValue(value=file_path)
            )
        ]
        if repo:
            must.append(
                models.FieldCondition(key="repo", match=models.MatchValue(value=repo))
            )

        results = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=models.Filter(must=must),
            with_payload=True,
            limit=200,
        )[0]

        return [
            {
                "symbol_name": p.payload.get("symbol_name", ""),
                "chunk_type": p.payload.get("chunk_type", ""),
                "signature": p.payload.get("signature", ""),
                "start_line": p.payload.get("start_line", 0),
                "end_line": p.payload.get("end_line", 0),
            }
            for p in results
        ]

    def count(self) -> int:
        return self.client.count(collection_name=self.collection).count


def _build_filter(filters: dict | None) -> models.Filter | None:
    if not filters:
        return None
    must = []
    for key, value in filters.items():
        if value is not None:
            must.append(
                models.FieldCondition(key=key, match=models.MatchValue(value=value))
            )
    return models.Filter(must=must) if must else None


def _deterministic_uuid(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))
