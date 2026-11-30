"""Hybrid retrieval: BM25 (lexical) + embeddings (semantic), merged with Reciprocal Rank Fusion."""

from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from support_agent.config import Settings
from support_agent.retrieval.documents import Chunk, load_chunks, tokenize
from support_agent.retrieval.vector import InMemoryVectorStore, PgVectorStore, VectorStore

RRF_K = 60  # standard constant from Cormack et al. (2009)


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    vector_rank: int | None


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], vector_store: VectorStore):
        self.chunks = {c.id: c for c in chunks}
        self._ids = [c.id for c in chunks]
        self._bm25 = BM25Okapi([tokenize(c.content) for c in chunks])
        self.vector_store = vector_store

    def bm25_search(self, query: str, k: int) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self._ids, scores), key=lambda p: p[1], reverse=True)
        return [cid for cid, s in ranked[:k] if s > 0]

    def search(self, query: str, k: int = 4) -> list[ScoredChunk]:
        candidates = max(k * 3, 10)
        lexical = self.bm25_search(query, candidates)
        semantic = self.vector_store.search(query, candidates)
        fused = reciprocal_rank_fusion([lexical, semantic])
        ranked = sorted(fused.items(), key=lambda p: p[1], reverse=True)[:k]
        return [
            ScoredChunk(
                chunk=self.chunks[cid],
                score=score,
                bm25_rank=lexical.index(cid) if cid in lexical else None,
                vector_rank=semantic.index(cid) if cid in semantic else None,
            )
            for cid, score in ranked
        ]


def build_retriever(settings: Settings) -> HybridRetriever:
    from support_agent.llm import get_embeddings

    chunks = load_chunks(settings.data_dir / "policies")
    embeddings = get_embeddings(settings)
    store: VectorStore
    if settings.database_url:
        store = PgVectorStore(settings.database_url, embeddings)
    else:
        store = InMemoryVectorStore(embeddings)
    store.index(chunks)
    return HybridRetriever(chunks, store)
