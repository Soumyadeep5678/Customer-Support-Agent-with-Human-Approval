"""Vector stores: in-memory (numpy) for local runs and tests, Postgres + pgvector for deployment."""

from typing import Protocol

import numpy as np
from langchain_core.embeddings import Embeddings

from support_agent.retrieval.documents import Chunk


class VectorStore(Protocol):
    def index(self, chunks: list[Chunk]) -> None: ...

    def search(self, query: str, k: int) -> list[str]: ...


class InMemoryVectorStore:
    def __init__(self, embeddings: Embeddings):
        self.embeddings = embeddings
        self._ids: list[str] = []
        self._matrix = np.empty((0, 0))

    def index(self, chunks: list[Chunk]) -> None:
        self._ids = [c.id for c in chunks]
        vectors = np.array(self.embeddings.embed_documents([c.content for c in chunks]))
        self._matrix = vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)

    def search(self, query: str, k: int) -> list[str]:
        q = np.array(self.embeddings.embed_query(query))
        q = q / max(np.linalg.norm(q), 1e-12)
        sims = self._matrix @ q
        order = np.argsort(-sims)[:k]
        return [self._ids[i] for i in order if sims[i] > 0]


class PgVectorStore:
    """Stores chunk embeddings in a `policy_chunks` table and searches by cosine distance."""

    def __init__(self, database_url: str, embeddings: Embeddings):
        self.database_url = database_url
        self.embeddings = embeddings

    def _connect(self):
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.database_url, autocommit=True)
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        return conn

    def index(self, chunks: list[Chunk]) -> None:
        vectors = self.embeddings.embed_documents([c.content for c in chunks])
        dim = len(vectors[0])
        with self._connect() as conn:
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS policy_chunks ("
                f"id text PRIMARY KEY, source text, title text, body text, embedding vector({dim}))"
            )
            with conn.cursor() as cur:
                for chunk, vec in zip(chunks, vectors):
                    cur.execute(
                        "INSERT INTO policy_chunks (id, source, title, body, embedding) "
                        "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (id) DO UPDATE SET "
                        "body = EXCLUDED.body, title = EXCLUDED.title, embedding = EXCLUDED.embedding",
                        (chunk.id, chunk.source, chunk.title, chunk.text, np.array(vec)),
                    )

    def search(self, query: str, k: int) -> list[str]:
        q = np.array(self.embeddings.embed_query(query))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id FROM policy_chunks ORDER BY embedding <=> %s LIMIT %s", (q, k)
            ).fetchall()
        return [r[0] for r in rows]
