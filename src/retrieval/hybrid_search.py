"""Hybrid search with RRF fusion and cross-encoder reranking for code."""

import logging

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from src.config import settings
from src.indexing.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)


class HybridSearcher:
    def __init__(self, store: QdrantStore):
        self.store = store
        self.dense_model = TextEmbedding(
            model_name=settings.dense_model, cache_dir=settings.model_cache_dir
        )
        self.sparse_model = SparseTextEmbedding(
            model_name=settings.sparse_model, cache_dir=settings.model_cache_dir
        )
        self.reranker = TextCrossEncoder(
            model_name=settings.reranker_model, cache_dir=settings.model_cache_dir
        )

    def search(
        self,
        query: str,
        top_k: int | None = None,
        repo: str | None = None,
        language: str | None = None,
        rerank: bool = True,
    ) -> list[dict]:
        """Execute hybrid search over code chunks.

        Args:
            query: Search query text.
            top_k: Number of final results.
            repo: Optional filter by repository name.
            language: Optional filter by programming language.
            rerank: Whether to apply cross-encoder reranking.
        """
        final_k = top_k or settings.rerank_top_k
        retrieve_k = settings.search_top_k

        filters = {}
        if repo:
            filters["repo"] = repo
        if language:
            filters["language"] = language
        filters = filters or None

        # 1. Encode query
        dense_vec = list(self.dense_model.embed([query]))[0].tolist()
        sparse_vec_raw = list(self.sparse_model.embed([query]))[0]
        sparse_vec = {
            "indices": sparse_vec_raw.indices.tolist(),
            "values": sparse_vec_raw.values.tolist(),
        }

        # 2. Dual retrieval
        dense_hits = self.store.search_dense(dense_vec, top_k=retrieve_k, filters=filters)
        sparse_hits = self.store.search_sparse(sparse_vec, top_k=retrieve_k, filters=filters)

        # 3. RRF fusion
        fused = _rrf_fusion(dense_hits, sparse_hits, k=60)
        candidates = fused[:retrieve_k]

        if not candidates:
            return []

        # 4. Rerank
        if rerank and len(candidates) > 1:
            candidates = self._rerank(query, candidates, top_k=final_k)
        else:
            candidates = candidates[:final_k]

        return candidates

    def _rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        # Include signature in rerank input for better context
        texts = []
        for c in candidates:
            sig = c.get("metadata", {}).get("signature", "")
            text = c["text"]
            if sig and not text.startswith(sig):
                text = f"{sig}\n\n{text}"
            texts.append(text)

        scores = list(self.reranker.rerank(query, texts))
        for candidate, score in zip(candidates, scores):
            candidate["rerank_score"] = float(score)

        candidates.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        return candidates[:top_k]


def _rrf_fusion(dense_hits: list, sparse_hits: list, k: int = 60) -> list[dict]:
    scores: dict[str, float] = {}
    payloads: dict[str, dict] = {}

    for rank, hit in enumerate(dense_hits):
        chunk_id = hit.payload.get("chunk_id", hit.id)
        scores[chunk_id] = scores.get(chunk_id, 0) + 1.0 / (k + rank + 1)
        payloads[chunk_id] = hit.payload

    for rank, hit in enumerate(sparse_hits):
        chunk_id = hit.payload.get("chunk_id", hit.id)
        scores[chunk_id] = scores.get(chunk_id, 0) + 1.0 / (k + rank + 1)
        payloads[chunk_id] = hit.payload

    sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)

    results = []
    for cid in sorted_ids:
        payload = payloads[cid]
        results.append({
            "chunk_id": cid,
            "text": payload.get("text", ""),
            "score": scores[cid],
            "metadata": {k: v for k, v in payload.items() if k != "text"},
        })
    return results
