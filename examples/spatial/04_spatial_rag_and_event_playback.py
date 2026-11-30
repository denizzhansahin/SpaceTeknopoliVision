#!/usr/bin/env python3
"""Example 04: Spatial Vision-RAG Querying and Temporal Event Playback Scrubber.

Phase 23 Public API Example.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from spaceteknopolivision.spatial.contracts import EntityId, IdentityStatus, EntityRecord
from spaceteknopolivision.spatial.entities import EntityStore
from spaceteknopolivision.spatial.operator import TimelinePlaybackScrubber
from spaceteknopolivision.spatial.rag import (
    EmbeddingRecord,
    SpatialVisionRAGEngine,
    VectorMemoryStore,
    compute_deterministic_embedding,
)


def main() -> None:
    print("[STV Example 04] Running Spatial Vision-RAG & Event Playback Scrubber...")

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "rag_demo.db"
        e_store = EntityStore(str(db_path))
        v_store = VectorMemoryStore(str(db_path))

        # Register entity and index vector
        e_store.register_entity(
            EntityRecord(
                entity_id=EntityId("keys_01"),
                canonical_label="car_keys",
                identity_status=IdentityStatus.CONFIRMED,
            )
        )

        emb = compute_deterministic_embedding("car_keys on the kitchen table")
        v_store.upsert_embedding(
            EmbeddingRecord(
                embedding_id="vec_keys_01",
                entity_id="keys_01",
                vector=emb,
                dimension=len(emb),
                metadata={"canonical_label": "car_keys", "room": "kitchen", "support_surface": "table"},
            )
        )

        # 1. Ask Spatial Vision-RAG
        rag_engine = SpatialVisionRAGEngine(vector_store=v_store, entity_store=e_store)
        response = rag_engine.ask("Where are my car keys?")
        print(f"RAG Intent : {response.query_intent.value}")
        print(f"RAG Status : {response.status.value}")
        print(f"Answer     : {response.calibrated_answer_text}")
        assert response.entity_id == "keys_01"

        # 2. Timeline scrubber and evidence playback
        scrubber = TimelinePlaybackScrubber(e_store)
        scrubber.record_event(
            event_id="ev_001",
            entity_id="keys_01",
            timestamp_ns=1_000_000_000,
            event_type="PLACEMENT",
            description="Car keys placed on kitchen table",
            camera_pose_world={"x": 2.0, "y": 1.0, "z": 1.2},
            keyframe_index=42,
            evidence_crop_path="/tmp/crops/keys_k42.png",
            bounding_box=[100, 80, 160, 140],
        )

        events = scrubber.list_events()
        print(f"\nTimeline scrubber recorded {len(events)} events.")
        assert len(events) == 1
        assert events[0].keyframe_index == 42
        assert events[0].evidence_crop_path == "/tmp/crops/keys_k42.png"

        # Scrub to timestamp
        scrubbed = scrubber.scrub_to_timestamp(target_timestamp_ns=1_000_100_000)
        assert scrubbed is not None
        print(f"Scrubbed closest event: '{scrubbed.description}' at t={scrubbed.timestamp_utc}")
        if hasattr(v_store, "close"):
            v_store.close()
        e_store.close()

    print("[STV Example 04] Successfully completed!")


if __name__ == "__main__":
    main()
