import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest

from spaceteknopolivision.spatial.contracts import (
    EntityId,
    IdentityStatus,
)
from spaceteknopolivision.spatial.entities.store import EntityStore
from spaceteknopolivision.spatial.discovery import (
    ClusterMatchResult,
    MultiViewClusterer,
    NoveltyScore,
    ObjectnessQuality,
    UnknownObjectBootstrapper,
    evaluate_crop_objectness,
)


def test_objectness_quality_gate():
    # 1. High-quality physical object crop (64x64 with high contrast pattern)
    valid_crop = np.zeros((64, 64, 3), dtype=np.uint8)
    for y in range(0, 64, 8):
        for x in range(0, 64, 8):
            if ((x // 8) % 2) ^ ((y // 8) % 2):
                valid_crop[y:y+8, x:x+8] = 220
    q_valid = evaluate_crop_objectness(valid_crop)
    assert q_valid.is_valid is True
    assert q_valid.area_pixels >= 4000.0
    assert q_valid.contrast_variance > 0.05
    assert q_valid.edge_sharpness > 0.08
    assert q_valid.reason == "OK"

    # 2. Blank flat crop (zero contrast variance)
    flat_crop = np.full((64, 64, 3), 128, dtype=np.uint8)
    q_flat = evaluate_crop_objectness(flat_crop)
    assert q_flat.is_valid is False
    assert q_flat.reason == "LOW_CONTRAST"

    # 3. Tiny degenerate patch (6x6 = 36 pixels < 100 threshold)
    tiny_crop = np.random.randint(0, 255, (6, 6, 3), dtype=np.uint8)
    q_tiny = evaluate_crop_objectness(tiny_crop)
    assert q_tiny.is_valid is False
    assert q_tiny.reason == "TINY_MASK_AREA"


def test_prototype_novelty_scoring():
    store = EntityStore(":memory:")
    bootstrapper = UnknownObjectBootstrapper(store, novelty_threshold=0.40)

    # 3 Known Class Prototypes in 8-dimensional space
    proto_mug = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    proto_laptop = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    proto_phone = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    bootstrapper.set_prototype("mug", proto_mug)
    bootstrapper.set_prototype("laptop", proto_laptop)
    bootstrapper.set_prototype("phone", proto_phone)

    # 1. Known instance close to "mug"
    known_emb = np.array([0.96, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    nov_known = bootstrapper.compute_novelty(known_emb)
    assert nov_known.is_unknown_candidate is False
    assert nov_known.nearest_prototype_id == "mug"
    assert nov_known.novelty_score < 0.10

    # 2. Unseen novel object instance along orthogonal dimension 7
    novel_emb = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    nov_novel = bootstrapper.compute_novelty(novel_emb)
    assert nov_novel.is_unknown_candidate is True
    assert nov_novel.novelty_score >= 0.70


def test_unknown_bootstrapper_new_provisional_entity_creation():
    store = EntityStore(":memory:")
    bootstrapper = UnknownObjectBootstrapper(store, novelty_threshold=0.40)
    bootstrapper.set_prototype("chair", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

    # High quality crop
    crop = np.zeros((32, 32, 3), dtype=np.uint8)
    crop[:16, :16] = 200
    crop[16:, 16:] = 200

    novel_emb = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    spatial_pos = (1.5, 2.0, 0.8)

    outcome, ent, cluster_res = bootstrapper.process_observation(
        embedding=novel_emb,
        crop_image=crop,
        spatial_pos=spatial_pos,
        timestamp_ns=1_000_000,
    )

    assert outcome == "NEW_PROVISIONAL_CREATED"
    assert ent is not None
    assert ent.canonical_label == "new_object_1"
    assert ent.identity_status == IdentityStatus.PROVISIONAL
    assert ent.object_state["class_hypotheses"][0]["label"] == "unknown"
    assert ent.object_state["class_hypotheses"][0]["probability"] == 1.0
    assert cluster_res.decision_state == "NewProvisional"
    assert cluster_res.assigned_entity_id == ent.entity_id.value

    # Verify view was stored in view bank
    stored_ent = store.get_entity(ent.entity_id)
    assert stored_ent is not None
    bank = store.get_view_bank(ent.entity_id)
    assert len(bank.descriptors) == 1


def test_multi_view_deduplication_clusters_same_novel_object():
    store = EntityStore(":memory:")
    bootstrapper = UnknownObjectBootstrapper(store, novelty_threshold=0.40)
    bootstrapper.set_prototype("chair", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

    crop = np.zeros((32, 32, 3), dtype=np.uint8)
    crop[:16, :16] = 200
    crop[16:, 16:] = 200

    base_pos = (1.5, 2.0, 0.8)
    base_emb = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    # 1. First observation: creates new_object_1
    out_1, ent_1, _ = bootstrapper.process_observation(
        embedding=base_emb,
        crop_image=crop,
        spatial_pos=base_pos,
        timestamp_ns=1_000_000,
    )
    assert out_1 == "NEW_PROVISIONAL_CREATED"
    assert ent_1.canonical_label == "new_object_1"

    # 2. Next 4 frames: slightly shifted camera positions (within 10 cm, cosine sim ~ 0.99)
    for i in range(1, 5):
        jittered_pos = (base_pos[0] + i * 0.02, base_pos[1] + i * 0.01, base_pos[2])
        jittered_emb = base_emb + np.array([0.0, 0.0, 0.01 * i, 0.0], dtype=np.float32)
        out_i, ent_i, cl_i = bootstrapper.process_observation(
            embedding=jittered_emb,
            crop_image=crop,
            spatial_pos=jittered_pos,
            timestamp_ns=1_000_000 + i * 33_333_333,
        )
        assert out_i == "MATCHED_EXISTING_PROVISIONAL"
        assert cl_i.decision_state == "Matched"
        assert cl_i.assigned_entity_id == ent_1.entity_id.value

    # Strict check: total entities in store must remain exactly 1 (no duplicate entity proliferation)
    all_entities = store.list_entities(include_tombstones=False)
    assert len(all_entities) == 1
    assert all_entities[0].entity_id == ent_1.entity_id

    # View bank persisted in DB has 5 recorded views, while diversity memory holds representative view(s)
    raw_views = store._conn.execute("SELECT count(*) FROM view_bank WHERE entity_id = ?", (ent_1.entity_id.value,)).fetchone()[0]
    assert raw_views == 5
    bank = store.get_view_bank(ent_1.entity_id)
    assert len(bank.descriptors) >= 1


def test_ambiguity_hold_prevents_premature_false_merge():
    store = EntityStore(":memory:")
    clusterer = MultiViewClusterer(max_spatial_dist=0.30, max_cosine_dist=0.25, ambiguity_margin=0.08)

    # Register two distinct clusters close to each other
    emb_1 = np.array([0.0, 0.0, 0.95, 0.3122], dtype=np.float32)
    emb_2 = np.array([0.0, 0.0, 0.3122, 0.95], dtype=np.float32)
    clusterer.register_cluster("ent_novel_0001", (1.0, 2.0, 0.5), emb_1)
    clusterer.register_cluster("ent_novel_0002", (1.2, 2.0, 0.5), emb_2)

    # Ambiguous candidate equidistant between both with mixed features
    ambig_pos = (1.1, 2.0, 0.5)
    ambig_emb = np.array([0.0, 0.0, 0.7071, 0.7071], dtype=np.float32)

    res = clusterer.match(ambig_pos, ambig_emb)
    assert res.decision_state == "AmbiguousHold"
    assert res.assigned_entity_id is None


def test_user_rename_loop_promotes_status_preserving_immutable_id():
    store = EntityStore(":memory:")
    bootstrapper = UnknownObjectBootstrapper(store, novelty_threshold=0.40)

    crop = np.zeros((32, 32, 3), dtype=np.uint8)
    crop[:16, :16] = 200
    crop[16:, 16:] = 200

    out, ent, _ = bootstrapper.process_observation(
        embedding=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        crop_image=crop,
        spatial_pos=(1.0, 1.0, 1.0),
        timestamp_ns=1000,
    )
    assert out == "NEW_PROVISIONAL_CREATED"
    orig_id = ent.entity_id.value
    assert ent.identity_status == IdentityStatus.PROVISIONAL

    # Human user renames the object
    success = bootstrapper.rename_entity(
        entity_id_str=orig_id,
        alias="vintage_gramophone",
        confirm=True,
        actor="curator_alice",
    )
    assert success is True

    updated_ent = store.get_entity(EntityId(orig_id))
    assert updated_ent is not None
    # entity_id must be strictly immutable!
    assert updated_ent.entity_id.value == orig_id
    assert updated_ent.canonical_label == "vintage_gramophone"
    assert "vintage_gramophone" in updated_ent.user_aliases
    assert updated_ent.identity_status == IdentityStatus.CONFIRMED

    # Audit trail verification
    audit = store.get_audit_log(EntityId(orig_id))
    assert len(audit) >= 1
    actors = [entry["actor"] for entry in audit]
    assert "curator_alice" in actors


def test_cli_entity_discover_and_cluster(tmp_path: Path):
    import spaceteknopolivision.cv as stv_cv

    db_path = tmp_path / "test_discovery.db"
    img_path = tmp_path / "novel_crop.png"

    # Create synthetic test image
    img = np.zeros((48, 48, 3), dtype=np.uint8)
    for y in range(0, 48, 8):
        for x in range(0, 48, 8):
            if ((x // 8) % 2) ^ ((y // 8) % 2):
                img[y:y+8, x:x+8] = 230
    stv_cv.imwrite(str(img_path), img)

    out_json = tmp_path / "discovery_report.json"

    # 1. CLI entity discover
    cmd_disc = [
        sys.executable,
        "-m",
        "spaceteknopolivision.cli",
        "session",
        "entity",
        "discover",
        "--db",
        str(db_path),
        "--image",
        str(img_path),
        "--novelty-threshold",
        "0.30",
        "--output-json",
        str(out_json),
    ]
    res_disc = subprocess.run(cmd_disc, capture_output=True, text=True, check=True)
    assert "Open-Set Unknown Object Discovery" in res_disc.stdout
    assert "NEW_PROVISIONAL_CREATED" in res_disc.stdout
    assert out_json.exists()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["outcome"] == "NEW_PROVISIONAL_CREATED"
    assert report["quality"]["is_valid"] is True

    # 2. CLI entity cluster
    out_cluster_json = tmp_path / "cluster_report.json"
    cmd_clust = [
        sys.executable,
        "-m",
        "spaceteknopolivision.cli",
        "session",
        "entity",
        "cluster",
        "--db",
        str(db_path),
        "--output-json",
        str(out_cluster_json),
    ]
    res_clust = subprocess.run(cmd_clust, capture_output=True, text=True, check=True)
    assert "Multi-View Provisional Cluster Audit" in res_clust.stdout
    assert out_cluster_json.exists()

    clust_data = json.loads(out_cluster_json.read_text(encoding="utf-8"))
    assert clust_data["total_provisional"] >= 1
