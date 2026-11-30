"""SpaceTeknopoliVision (STV) MCP Bridge - Qdrant Vector & Payload Store.
Conforms to Master Plan (21 October 2026) Section 6.3 & Section 6.10.
"""

from __future__ import annotations

import logging
import math
import uuid
from typing import Any, Dict, List, Optional

from mcp.schemas import QdrantPointRecord, STVEventPayload

logger = logging.getLogger("stv.mcp.qdrant")

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
    HAS_QDRANT_CLIENT = True
except ImportError:
    HAS_QDRANT_CLIENT = False


class InMemoryVectorStore:
    """Lightweight in-memory vector store for testing and hermetic CI."""

    def __init__(self, vector_dim: int = 768):
        self.vector_dim = vector_dim
        self.records: Dict[str, QdrantPointRecord] = {}

    def upsert(self, record: QdrantPointRecord) -> None:
        self.records[record.id] = record

    def cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        dot = sum(a * b for a, b in zip(v1, v2))
        norm1 = math.sqrt(sum(a * a for a in v1)) or 1.0
        norm2 = math.sqrt(sum(b * b for b in v2)) or 1.0
        return dot / (norm1 * norm2)

    def search(
        self,
        query_vector: List[float],
        tenant_id: str,
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Multi-tenant filtered cosine vector search (§6.3)."""
        results = []
        for rec in self.records.values():
            # Mandatory tenant filter (§6.3, §6.10)
            if rec.payload.get("tenant_id") != tenant_id:
                continue

            # Additional filters
            if filters:
                match = True
                for k, v in filters.items():
                    if rec.payload.get(k) != v:
                        match = False
                        break
                if not match:
                    continue

            sim = self.cosine_similarity(query_vector, rec.vector)
            results.append({
                "id": rec.id,
                "score": round(sim, 5),
                "payload": rec.payload,
            })

        # Sort descending by similarity
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:limit]


class QdrantStore:
    """Manages Qdrant vector database connections, collection initialization, and multi-tenant search."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:6333",
        collection_events: str = "stv_events_v1",
        collection_text_memory: str = "stv_text_memory_v1",
        vector_dim: int = 768,
        use_in_memory: bool = False,
    ):
        self.url = url
        self.collection_events = collection_events
        self.collection_text_memory = collection_text_memory
        self.vector_dim = vector_dim
        self.use_in_memory = use_in_memory

        self._in_memory_store = InMemoryVectorStore(vector_dim=self.vector_dim)
        self._client: Optional[Any] = None

        if not use_in_memory and HAS_QDRANT_CLIENT:
            try:
                self._client = QdrantClient(url=self.url, timeout=2.0)
                # Verify connection
                self._client.get_collections()
                self._ensure_collections()
            except Exception as e:
                logger.info("Live Qdrant instance unavailable at %s (%s). Using in-memory store.", url, e)
                self.use_in_memory = True
        else:
            self.use_in_memory = True

    def _ensure_collections(self) -> None:
        """Ensures Qdrant collections exist with proper vector dimensions and distance metric."""
        if not self._client or self.use_in_memory:
            return

        try:
            existing = [c.name for c in self._client.get_collections().collections]
            for col in (self.collection_events, self.collection_text_memory):
                if col not in existing:
                    self._client.create_collection(
                        collection_name=col,
                        vectors_config=VectorParams(size=self.vector_dim, distance=Distance.COSINE),
                    )
        except Exception as e:
            logger.warning("Could not auto-create Qdrant collections: %s", e)

    def upsert_event(
        self,
        payload: STVEventPayload,
        vector: List[float],
        point_id: Optional[str] = None,
        collection: Optional[str] = None,
    ) -> str:
        """Upserts an STV spatial event into Qdrant adhering to schema (§6.3)."""
        pid = point_id or str(uuid.uuid4())
        record = QdrantPointRecord.create(vector=vector, payload=payload, point_id=pid)

        # Always update in-memory cache/store
        self._in_memory_store.upsert(record)

        if not self.use_in_memory and self._client:
            col = collection or self.collection_events
            try:
                point = PointStruct(id=pid, vector=vector, payload=payload.to_dict())
                self._client.upsert(collection_name=col, points=[point])
            except Exception as e:
                logger.warning("Failed to upsert to live Qdrant (%s). In-memory copy kept.", e)

        return pid

    def search_events(
        self,
        query_vector: List[float],
        tenant_id: str,
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        collection: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Searches events in Qdrant with mandatory multi-tenant ACL filtering (§6.3, §6.10)."""
        if self.use_in_memory or not self._client:
            return self._in_memory_store.search(
                query_vector=query_vector,
                tenant_id=tenant_id,
                limit=limit,
                filters=filters,
            )

        col = collection or self.collection_events
        try:
            must_conditions = [FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id))]
            if filters:
                for k, v in filters.items():
                    must_conditions.append(FieldCondition(key=k, match=MatchValue(value=v)))

            q_filter = Filter(must=must_conditions)
            results = self._client.search(
                collection_name=col,
                query_vector=query_vector,
                query_filter=q_filter,
                limit=limit,
            )
            return [
                {
                    "id": str(r.id),
                    "score": round(float(r.score), 5),
                    "payload": r.payload,
                }
                for r in results
            ]
        except Exception as e:
            logger.warning("Live Qdrant search failed: %s. Using in-memory fallback.", e)
            return self._in_memory_store.search(
                query_vector=query_vector,
                tenant_id=tenant_id,
                limit=limit,
                filters=filters,
            )

    def count_events(self, tenant_id: str) -> int:
        """Counts stored events for a specific tenant."""
        return len([r for r in self._in_memory_store.records.values() if r.payload.get("tenant_id") == tenant_id])
