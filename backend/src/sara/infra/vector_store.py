from __future__ import annotations

import hashlib
import math
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, PointStruct, VectorParams

from sara.core.config import Settings, get_settings

SEMANTIC_COLLECTION = "sara_semantic_memory"
EPISODIC_COLLECTION = "sara_episodic_memory"


def deterministic_hash_embedding(text: str, dim: int = 384) -> list[float]:
    """Produce a normalized deterministic vector for offline/CPU-free testing."""
    values: list[float] = []
    seed = text.encode("utf-8")
    counter = 0
    while len(values) < dim:
        digest = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
        for idx in range(0, len(digest), 2):
            if len(values) >= dim:
                break
            raw = int.from_bytes(digest[idx : idx + 2], "big")
            values.append((raw / 32767.5) - 1.0)
        counter += 1

    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


class VectorMemoryStore:
    """Qdrant vector store manager supporting local disk, in-memory, and server modes."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_local_dirs()
        self.dim = self.settings.sara_embedding_dim

        if self.settings.sara_qdrant_mode == "memory":
            self.client = QdrantClient(location=":memory:")
        elif self.settings.sara_qdrant_mode == "local":
            self.client = QdrantClient(path=self.settings.sara_qdrant_local_path)
        else:
            self.client = QdrantClient(
                url=self.settings.sara_qdrant_url,
                api_key=self.settings.sara_qdrant_api_key,
            )

    def ensure_collections(self) -> None:
        """Create semantic and episodic memory collections if missing."""
        existing = {c.name for c in self.client.get_collections().collections}
        for name in (SEMANTIC_COLLECTION, EPISODIC_COLLECTION):
            if name not in existing:
                self.client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
                )

    def upsert_memory(
        self,
        collection_name: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        point_id: str | None = None,
        vector: list[float] | None = None,
    ) -> str:
        """Insert or update a memory item in Qdrant."""
        pid = point_id or str(uuid.uuid4())
        vec = vector or deterministic_hash_embedding(content, dim=self.dim)
        payload = {"content": content, **(metadata or {})}
        self.client.upsert(
            collection_name=collection_name,
            points=[PointStruct(id=pid, vector=vec, payload=payload)],
        )
        return pid

    def search_memory(
        self,
        collection_name: str,
        query: str,
        limit: int = 5,
        vector: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        """Query top-k similar memories from Qdrant."""
        vec = vector or deterministic_hash_embedding(query, dim=self.dim)
        response = self.client.query_points(
            collection_name=collection_name,
            query=vec,
            limit=limit,
        )
        return [
            {
                "id": str(point.id),
                "score": float(point.score),
                "payload": point.payload or {},
            }
            for point in response.points
        ]

    def health_check(self) -> dict[str, Any]:
        """Verify Qdrant collections are accessible."""
        try:
            cols = [c.name for c in self.client.get_collections().collections]
            return {
                "status": "ok",
                "mode": self.settings.sara_qdrant_mode,
                "collections": cols,
            }
        except (UnexpectedResponse, OSError, ValueError) as exc:
            return {"status": "error", "detail": str(exc)}

    def close(self) -> None:
        """Close Qdrant client handle."""
        self.client.close()
