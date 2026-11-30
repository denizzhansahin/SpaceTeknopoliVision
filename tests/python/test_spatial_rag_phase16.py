"""Unit and Integration Tests for Phase 16: Vector Memory and Spatial Vision-RAG.

Conforms to Planlama-19 Section 17, Section 24 Faz 16, SPAT-CAP-11 & ADR-0017:
- SPAT-T020: vector store stale/corrupt -> explicit rebuild/retrieval status; NO fake answer;
- Strict spatial grounding invariant: NO hallucinated coordinates if unobserved;
- Grounded "where is my_iphone?" query with last-seen timestamp, uncertainty, and coordinates;
- Multi-criteria evidence ranking (S_i = alpha*s + beta*q + gamma*r - delta*d);
- Model and dimension safety checks prohibiting vector space mixing;
- CLI command parity.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import pytest

from spaceteknopolivision.spatial.contracts import (
    CoordinateFrameId,
    Covariance6D,
    EntityId,
    EntityRecord,
    IdentityStatus,
    Transform3D,
)
from spaceteknopolivision.spatial.entities.store import EntityStore
from spaceteknopolivision.spatial.rag import (
    EmbeddingRecord,
    EvidenceItem,
    ModelMismatchError,
    QueryIntent,
    RAGResponse,
    RAGStatus,
    SourceType,
    SpatialHybridRetriever,
    SpatialQuery,
    SpatialVisionRAGEngine,
    TimeScope,
    VectorMemoryStore,
    VectorMetric,
    VectorStoreCorruptedError,
    compute_deterministic_embedding,
)


def make_pose(x: float, y: float, z: float) -> Transform3D:
    return Transform3D.from_quaternion(
        quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
        translation_xyz=[x, y, z],
        from_frame=CoordinateFrameId("object"),
        to_frame=CoordinateFrameId("world"),
    )


def test_spat_t020_corrupt_vector_store_rebuild_no_fake_answer(tmp_path: Path):
    """SPAT-T020: Vector store stale/corrupt -> explicit rebuild/retrieval status; NO fake answer."""
    db_file = tmp_path / "spat_t020_rag.db"
    v_store = VectorMemoryStore(str(db_file), dimension=128)
    e_store = EntityStore(str(db_file))

    # Register an entity
    eid = EntityId("phone_alpha")
    pose = make_pose(1.2, 0.5, 0.8)
    rec = EntityRecord(
        entity_id=eid,
        canonical_label="iPhone 15",
        user_aliases=("my_iphone",),
        identity_status=IdentityStatus.CONFIRMED,
        last_known_pose_world_from_object=pose,
        last_seen_ns=1_000_000_000,
    )
    e_store.register_entity(rec)

    engine = SpatialVisionRAGEngine(vector_store=v_store, entity_store=e_store)

    # 1. Normal state: query works
    resp_ok = engine.ask("where is my_iphone?")
    assert resp_ok.status == RAGStatus.FOUND
    assert resp_ok.entity_id == "phone_alpha"

    # 2. Corrupt or stale state (SPAT-T020)
    v_store.mark_corrupted(True)
    assert not v_store.verify_index_integrity()

    # Query during corruption
    resp_corrupt = engine.ask("where is my_iphone?")
    assert resp_corrupt.status == RAGStatus.INDEX_STALE_OR_CORRUPT
    assert resp_corrupt.rebuild_required is True
    # CRITICAL INVARIANT: NO fake coordinates or hallucinated assertions!
    assert resp_corrupt.last_known_pose_world is None
    assert "rebuild index is required" in resp_corrupt.calibrated_answer_text.lower()
    assert "SPAT-T020" in resp_corrupt.calibrated_answer_text

    # 3. Rebuild index restores healthy operation
    rebuild_ok = v_store.rebuild_index()
    assert rebuild_ok is True
    assert v_store.verify_index_integrity() is True

    # Post-rebuild query operates reliably
    resp_recovered = engine.ask("where is my_iphone?")
    assert resp_recovered.status == RAGStatus.FOUND
    assert resp_recovered.entity_id == "phone_alpha"


def test_strict_grounding_no_hallucinated_positions(tmp_path: Path):
    """Strict grounding invariant: If no observation evidence exists, NO invented position."""
    db_file = tmp_path / "grounding.db"
    v_store = VectorMemoryStore(str(db_file), dimension=128)
    e_store = EntityStore(str(db_file))
    engine = SpatialVisionRAGEngine(vector_store=v_store, entity_store=e_store)

    # Query for unobserved object
    resp = engine.ask("where are my car_keys?")
    assert resp.status == RAGStatus.NO_EVIDENCE
    assert resp.entity_id is None
    assert resp.last_known_pose_world is None
    assert resp.pose_covariance is None
    assert "No observation evidence found" in resp.calibrated_answer_text
    assert "Model asserts no unobserved physical position" in resp.calibrated_answer_text


def test_where_is_my_iphone_full_grounded_response(tmp_path: Path):
    """Grounded 'where is my_iphone?' response includes last seen time, coordinates, and uncertainty."""
    db_file = tmp_path / "iphone_rag.db"
    v_store = VectorMemoryStore(str(db_file), dimension=128)
    e_store = EntityStore(str(db_file))

    # Register phone with 3D pose and covariance
    eid = EntityId("phone_alpha")
    pose = make_pose(2.45, 1.80, 0.75)
    cov = Covariance6D.isotropic(0.04, 0.01)
    t_now = 2_000_000_000_000  # 2000s
    rec = EntityRecord(
        entity_id=eid,
        canonical_label="iPhone 15 Pro",
        user_aliases=("my_iphone", "telefonum"),
        identity_status=IdentityStatus.CONFIRMED,
        last_known_pose_world_from_object=pose,
        pose_covariance=cov,
        last_seen_ns=t_now - 45_000_000_000, # 45 seconds ago
    )
    e_store.register_entity(rec)

    # Also store an embedding in vector memory
    vec = compute_deterministic_embedding("iPhone 15 Pro", 128)
    emb = EmbeddingRecord(
        embedding_id="emb_phone_001",
        entity_id="phone_alpha",
        dimension=128,
        vector=vec,
        created_at_ns=rec.last_seen_ns,
    )
    v_store.upsert_embedding(emb)

    engine = SpatialVisionRAGEngine(vector_store=v_store, entity_store=e_store)

    resp = engine.ask("where is my_iphone?", current_time_ns=t_now)
    assert resp.status == RAGStatus.FOUND
    assert resp.entity_id == "phone_alpha"
    assert resp.canonical_label == "iPhone 15 Pro"
    assert resp.matched_alias == "my_iphone"
    assert resp.last_seen_timestamp_ns == rec.last_seen_ns
    assert resp.last_known_pose_world is not None
    t = resp.last_known_pose_world["translation"]
    assert abs(t[0] - 2.45) < 1e-4
    assert abs(t[1] - 1.80) < 1e-4
    assert abs(t[2] - 0.75) < 1e-4
    assert resp.pose_covariance is not None
    assert len(resp.evidence_list) >= 1
    # Check calibrated text contains metrics
    assert "2.45" in resp.calibrated_answer_text
    assert "1.80" in resp.calibrated_answer_text
    assert "45.0s ago" in resp.calibrated_answer_text


def test_hybrid_retrieval_spatial_and_temporal_filters(tmp_path: Path):
    """Hybrid retrieval combines vector similarity with time-window and room filters."""
    db_file = tmp_path / "hybrid.db"
    v_store = VectorMemoryStore(str(db_file), dimension=128)
    e_store = EntityStore(str(db_file))

    t_base = 10_000_000_000_000  # base time

    # Mock scene graph helper
    class MockSceneGraph:
        def get_entity_room(self, eid: str) -> str:
            return "kitchen" if eid == "phone_kitchen" else "bedroom"

    mock_sg = MockSceneGraph()

    # 1. Phone in kitchen (recent)
    rec1 = EntityRecord(
        entity_id=EntityId("phone_kitchen"),
        canonical_label="Kitchen Phone",
        user_aliases=("phone",),
        identity_status=IdentityStatus.CONFIRMED,
        last_known_pose_world_from_object=make_pose(1.0, 1.0, 0.8),
        last_seen_ns=t_base - 300 * 1_000_000_000, # 5 min ago
    )
    e_store.register_entity(rec1)
    vec1 = compute_deterministic_embedding("phone_kitchen", 128)
    v_store.upsert_embedding(EmbeddingRecord("emb_k", entity_id="phone_kitchen", dimension=128, vector=vec1, created_at_ns=rec1.last_seen_ns))

    # 2. Phone in bedroom (stale - 48h ago)
    rec2 = EntityRecord(
        entity_id=EntityId("phone_bedroom"),
        canonical_label="Bedroom Phone",
        user_aliases=("phone",),
        identity_status=IdentityStatus.CONFIRMED,
        last_known_pose_world_from_object=make_pose(5.0, 3.0, 0.8),
        last_seen_ns=t_base - 172800 * 1_000_000_000, # 48h ago
    )
    e_store.register_entity(rec2)
    vec2 = compute_deterministic_embedding("phone_bedroom", 128)
    v_store.upsert_embedding(EmbeddingRecord("emb_b", entity_id="phone_bedroom", dimension=128, vector=vec2, created_at_ns=rec2.last_seen_ns))

    retriever = SpatialHybridRetriever(vector_store=v_store, entity_store=e_store, scene_graph=mock_sg)

    # Query with room filter for kitchen
    q_kitchen = SpatialQuery(query_text="phone", entity_alias="phone", room_id="kitchen")
    st_k, evs_k, top_k = retriever.retrieve(q_kitchen, current_time_ns=t_base)
    assert st_k == RAGStatus.FOUND
    assert len(evs_k) == 1
    assert evs_k[0].entity_id == "phone_kitchen"
    assert evs_k[0].room_label == "kitchen"

    # Query with TimeScope RECENT_1H (should exclude bedroom phone from 48h ago)
    q_recent = SpatialQuery(query_text="phone", entity_alias="phone", time_scope=TimeScope.RECENT_1H)
    st_r, evs_r, top_r = retriever.retrieve(q_recent, current_time_ns=t_base)
    assert st_r == RAGStatus.FOUND
    assert all(e.entity_id != "phone_bedroom" for e in evs_r)


def test_dimension_and_model_safety(tmp_path: Path):
    """Model and dimension safety check prevents model soup."""
    db_file = tmp_path / "dim_safety.db"
    store = VectorMemoryStore(str(db_file), dimension=128, model_id="embed-v1")

    # Incompatible dimension
    bad_dim_rec = EmbeddingRecord(
        embedding_id="bad_dim",
        dimension=256,
        model_id="embed-v1",
        vector=np.zeros(256, dtype=np.float32),
    )
    with pytest.raises(ModelMismatchError):
        store.upsert_embedding(bad_dim_rec)

    # Incompatible model_id
    bad_model_rec = EmbeddingRecord(
        embedding_id="bad_model",
        dimension=128,
        model_id="other-embed-v2",
        vector=np.zeros(128, dtype=np.float32),
    )
    with pytest.raises(ModelMismatchError):
        store.upsert_embedding(bad_model_rec)

    # Query with wrong dimension
    with pytest.raises(ModelMismatchError):
        store.query_nearest(np.zeros(64, dtype=np.float32))


def test_cli_rag_commands(tmp_path: Path, monkeypatch, capsys):
    """CLI parity: session rag query, search-similar, index-status."""
    import sys
    from spaceteknopolivision.cli import main

    db_file = tmp_path / "cli_rag.db"
    e_store = EntityStore(str(db_file))
    v_store = VectorMemoryStore(str(db_file), dimension=256)

    eid = EntityId("phone_cli")
    e_store.register_entity(EntityRecord(
        entity_id=eid,
        canonical_label="CLI iPhone",
        user_aliases=("my_iphone",),
        identity_status=IdentityStatus.CONFIRMED,
        last_known_pose_world_from_object=make_pose(1.0, 2.0, 3.0),
        last_seen_ns=1_000_000_000,
    ))
    e_store.close()

    # 1. CLI query JSON
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stv",
            "session",
            "rag",
            "query",
            "--query",
            "where is my_iphone?",
            "--db",
            str(db_file),
            "--json",
        ],
    )
    main()
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["status"] == "FOUND"
    assert data["entity_id"] == "phone_cli"

    # 2. CLI index-status
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stv",
            "session",
            "rag",
            "index-status",
            "--db",
            str(db_file),
        ],
    )
    main()
    out_idx = capsys.readouterr().out
    assert "HEALTHY" in out_idx
    assert "Dimension        : 256" in out_idx

    # 3. CLI search-similar synthetic
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stv",
            "session",
            "rag",
            "search-similar",
            "--image",
            "synthetic",
            "--db",
            str(db_file),
        ],
    )
    main()
    out_sim = capsys.readouterr().out
    assert "Vector Memory Nearest Search" in out_sim
