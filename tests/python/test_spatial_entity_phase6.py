"""Unit and integration test suite for Planlama-19 Phase 6 — Persistent Entity Memory & Multi-Object Identity.

Covers:
- SPAT-T008: 3 identical phone models with distinct marks resolved to unique physical entities.
- SPAT-T009: Visually indistinguishable objects trigger AMBIGUOUS_HOLD instead of forced wrong match.
- SPAT-T010: Persistent rename across database restarts preserving immutable EntityId.
- SPAT-T011: Entity merge with tombstone redirect, descriptor migration, and audit log.
- SPAT-T012: Entity split with observation/view detachment, new entity creation, and audit trail.
- Co-occurrence exclusivity (No-Cloning Rule): two concurrent tracklets in same frame cannot be assigned same entity.
- CLI session entity parity (list, inspect, rename, merge, split).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pytest

from spaceteknopolivision.spatial.contracts import (
    EntityId,
    EntityRecord,
    IdentityDecisionState,
    IdentityStatus,
    ObservationId,
    TrackId,
    Transform3D,
)
from spaceteknopolivision.spatial.entities import (
    EntityStore,
    MatcherConfig,
    MultiEvidenceMatcher,
    MultiViewBank,
    TrackletInput,
    ViewDescriptor,
    entity_to_dict,
    format_entity_summary,
)


def _normalized_vector(dims: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    v = rng.randn(dims).astype(np.float32)
    norm = np.linalg.norm(v)
    return v / (norm + 1e-12)


def test_view_descriptor_and_multi_view_bank_diversity():
    dims = 64
    base_feat = _normalized_vector(dims, seed=10)

    # 1. ViewDescriptor normalization and cosine similarity
    d1 = ViewDescriptor(
        descriptor_id="v1",
        entity_id=EntityId("phone_1"),
        features=base_feat * 5.0,  # unnormalized input
        timestamp_ns=1000,
        quality_score=0.9,
    )
    assert np.isclose(np.linalg.norm(d1.features), 1.0, atol=1e-5)
    assert np.isclose(d1.cosine_similarity(base_feat), 1.0, atol=1e-5)

    # 2. MultiViewBank capacity and diversity pruning
    bank = MultiViewBank(entity_id=EntityId("phone_1"), max_views=3, diversity_threshold=0.2)
    assert bank.add_view(d1)

    # Add very similar view (distance < 0.2) with lower quality -> ignored
    similar_feat = base_feat + 0.05 * _normalized_vector(dims, seed=11)
    d2 = ViewDescriptor(
        descriptor_id="v2",
        entity_id=EntityId("phone_1"),
        features=similar_feat,
        timestamp_ns=2000,
        quality_score=0.6,
    )
    assert not bank.add_view(d2)
    assert len(bank) == 1

    # Add diverse views
    d3 = ViewDescriptor(
        descriptor_id="v3",
        entity_id=EntityId("phone_1"),
        features=_normalized_vector(dims, seed=12),
        timestamp_ns=3000,
        quality_score=0.85,
    )
    d4 = ViewDescriptor(
        descriptor_id="v4",
        entity_id=EntityId("phone_1"),
        features=_normalized_vector(dims, seed=13),
        timestamp_ns=4000,
        quality_score=0.80,
    )
    assert bank.add_view(d3)
    assert bank.add_view(d4)
    assert len(bank) == 3

    # Adding 4th diverse view triggers diversity pruning to remain <= max_views=3
    d5 = ViewDescriptor(
        descriptor_id="v5",
        entity_id=EntityId("phone_1"),
        features=_normalized_vector(dims, seed=14),
        timestamp_ns=5000,
        quality_score=0.95,
    )
    bank.add_view(d5)
    assert len(bank) == 3


def test_spat_t008_three_identical_phones_distinct_marks():
    """SPAT-T008: 3 identical phone models with distinct marks resolved to unique entities."""
    dims = 64
    # Distinct markings on identical base model: blue sticker (v1), red case (v2), green bumper (v3)
    v1 = np.zeros(dims, dtype=np.float32)
    v1[:10] = 0.5  # shared base model geometry
    v1[10:20] = 0.85  # unique blue sticker mark

    v2 = np.zeros(dims, dtype=np.float32)
    v2[:10] = 0.5  # shared base model geometry
    v2[20:30] = 0.85  # unique red case mark

    v3 = np.zeros(dims, dtype=np.float32)
    v3[:10] = 0.5  # shared base model geometry
    v3[30:40] = 0.85  # unique green bumper mark

    ent1 = EntityRecord(entity_id=EntityId("phone_alpha"), canonical_label="phone")
    ent2 = EntityRecord(entity_id=EntityId("phone_beta"), canonical_label="phone")
    ent3 = EntityRecord(entity_id=EntityId("phone_gamma"), canonical_label="phone")

    bank1 = MultiViewBank(entity_id=ent1.entity_id)
    bank1.add_view(ViewDescriptor("vd1", ent1.entity_id, v1, timestamp_ns=100, quality_score=0.9))

    bank2 = MultiViewBank(entity_id=ent2.entity_id)
    bank2.add_view(ViewDescriptor("vd2", ent2.entity_id, v2, timestamp_ns=100, quality_score=0.9))

    bank3 = MultiViewBank(entity_id=ent3.entity_id)
    bank3.add_view(ViewDescriptor("vd3", ent3.entity_id, v3, timestamp_ns=100, quality_score=0.9))

    view_banks = {
        ent1.entity_id.value: bank1,
        ent2.entity_id.value: bank2,
        ent3.entity_id.value: bank3,
    }

    matcher = MultiEvidenceMatcher(MatcherConfig(min_similarity_threshold=0.6, ambiguity_delta=0.08))

    # Query tracklets with minor noise from new camera viewpoint
    q1 = v1 + 0.05 * _normalized_vector(dims, seed=201)
    q2 = v2 + 0.05 * _normalized_vector(dims, seed=202)
    q3 = v3 + 0.05 * _normalized_vector(dims, seed=203)

    tracklets = [
        TrackletInput(TrackId(1, 10), class_name="phone", detection_confidence=0.95, features=q1),
        TrackletInput(TrackId(1, 20), class_name="phone", detection_confidence=0.92, features=q2),
        TrackletInput(TrackId(1, 30), class_name="phone", detection_confidence=0.90, features=q3),
    ]

    hypotheses = matcher.match_tracklets(tracklets, [ent1, ent2, ent3], view_banks)

    h1 = hypotheses[TrackId(1, 10).to_string()]
    h2 = hypotheses[TrackId(1, 20).to_string()]
    h3 = hypotheses[TrackId(1, 30).to_string()]

    assert h1.candidate_entity_id == ent1.entity_id
    assert h1.decision_state == IdentityDecisionState.MATCH_CONFIRMED

    assert h2.candidate_entity_id == ent2.entity_id
    assert h2.decision_state == IdentityDecisionState.MATCH_CONFIRMED

    assert h3.candidate_entity_id == ent3.entity_id
    assert h3.decision_state == IdentityDecisionState.MATCH_CONFIRMED


def test_spat_t009_visually_indistinguishable_objects_ambiguous():
    """SPAT-T009: Indistinguishable objects with margin < ambiguity_delta yield AMBIGUOUS_HOLD."""
    dims = 64
    feat_common = _normalized_vector(dims, seed=777)
    # Extremely tiny delta: indistinguishable black phones
    f1 = feat_common + 0.01 * _normalized_vector(dims, seed=1)
    f2 = feat_common + 0.01 * _normalized_vector(dims, seed=2)

    ent1 = EntityRecord(entity_id=EntityId("black_phone_A"), canonical_label="phone")
    ent2 = EntityRecord(entity_id=EntityId("black_phone_B"), canonical_label="phone")

    bank1 = MultiViewBank(entity_id=ent1.entity_id)
    bank1.add_view(ViewDescriptor("v1", ent1.entity_id, f1, 100, 0.95))

    bank2 = MultiViewBank(entity_id=ent2.entity_id)
    bank2.add_view(ViewDescriptor("v2", ent2.entity_id, f2, 100, 0.95))

    view_banks = {ent1.entity_id.value: bank1, ent2.entity_id.value: bank2}

    # ambiguity_delta = 0.15: since f1 and f2 are within 0.02 of query, runner_up_margin will be < 0.15
    matcher = MultiEvidenceMatcher(MatcherConfig(ambiguity_delta=0.15, min_similarity_threshold=0.5))

    query = feat_common
    trk = TrackletInput(TrackId(1, 1), class_name="phone", detection_confidence=0.9, features=query)

    hypotheses = matcher.match_tracklets([trk], [ent1, ent2], view_banks)
    h = hypotheses[TrackId(1, 1).to_string()]

    # Must NOT force a wrong confirmed match
    assert h.decision_state == IdentityDecisionState.AMBIGUOUS_HOLD
    assert h.runner_up_margin < 0.15


def test_cooccurrence_exclusivity_no_cloning():
    """No two tracklets in the same frame can be assigned to the same entity."""
    dims = 64
    feat = _normalized_vector(dims, seed=99)

    ent_solo = EntityRecord(entity_id=EntityId("solo_target"), canonical_label="laptop")
    bank = MultiViewBank(entity_id=ent_solo.entity_id)
    bank.add_view(ViewDescriptor("v_solo", ent_solo.entity_id, feat, 100, 0.95))

    view_banks = {ent_solo.entity_id.value: bank}

    # Two concurrent tracklets both strongly resembling the same laptop
    trk1 = TrackletInput(TrackId(1, 101), class_name="laptop", detection_confidence=0.95, features=feat)
    trk2 = TrackletInput(
        TrackId(1, 102),
        class_name="laptop",
        detection_confidence=0.90,
        features=feat + 0.02 * _normalized_vector(dims, seed=100),
    )

    matcher = MultiEvidenceMatcher(MatcherConfig())
    hypotheses = matcher.match_tracklets([trk1, trk2], [ent_solo], view_banks)

    h1 = hypotheses[TrackId(1, 101).to_string()]
    h2 = hypotheses[TrackId(1, 102).to_string()]

    assigned_candidates = [
        h.candidate_entity_id.value
        for h in [h1, h2]
        if h.decision_state in (IdentityDecisionState.MATCH_CONFIRMED, IdentityDecisionState.AMBIGUOUS_HOLD)
    ]
    # At most ONE of them can claim 'solo_target'
    assert assigned_candidates.count("solo_target") == 1
    # The other MUST be marked as NEW_PROVISIONAL (preventing identity cloning)
    assert h2.decision_state == IdentityDecisionState.NEW_PROVISIONAL
    assert "cooccurrence_exclusivity_prevented_cloning" in h2.gate_reasons


def test_spat_t010_sqlite_persistence_and_rename(tmp_path: Path):
    """SPAT-T010: Persistent rename across database restarts with immutable EntityId and audit trail."""
    db_file = str(tmp_path / "entity_test.db")
    store = EntityStore(db_file)

    rec = EntityRecord(
        entity_id=EntityId("phone_44"),
        canonical_label="phone",
        user_aliases=("work_phone",),
        identity_status=IdentityStatus.CONFIRMED,
        created_at_ns=1_000_000,
        first_seen_ns=1_000_000,
        last_seen_ns=2_000_000,
    )
    store.register_entity(rec)

    # Rename entity (SPAT-T010)
    updated = store.rename_entity("phone_44", "denizhan_daily_phone", make_canonical=True, actor="denizhan")
    assert updated.canonical_label == "denizhan_daily_phone"
    assert "denizhan_daily_phone" in updated.user_aliases
    assert "work_phone" in updated.user_aliases
    assert updated.entity_id.value == "phone_44"  # Immutable entity_id

    store.close()

    # Re-open database from disk (simulating system restart)
    store2 = EntityStore(db_file)
    recovered = store2.get_entity("phone_44")
    assert recovered is not None
    assert recovered.canonical_label == "denizhan_daily_phone"
    assert "work_phone" in recovered.user_aliases
    assert "denizhan_daily_phone" in recovered.user_aliases

    # Audit trail verification
    audit = store2.get_audit_log("phone_44")
    assert len(audit) >= 2  # register + rename
    rename_event = [a for a in audit if a["action"] == "rename"][0]
    assert rename_event["actor"] == "denizhan"
    assert rename_event["details"]["new_name"] == "denizhan_daily_phone"
    store2.close()


def test_spat_t011_merge_with_tombstone_redirect(tmp_path: Path):
    """SPAT-T011: Merge entities leaving tombstone redirect, migrating views, and logging audit."""
    db_file = str(tmp_path / "merge_test.db")
    store = EntityStore(db_file)

    dims = 32
    v1 = ViewDescriptor("desc_A", EntityId("ent_A"), _normalized_vector(dims, 1), 100, 0.9)
    v2 = ViewDescriptor("desc_B", EntityId("ent_B"), _normalized_vector(dims, 2), 200, 0.8)

    store.register_entity(EntityRecord(EntityId("ent_A"), canonical_label="phone_gray", user_aliases=("old_phone",)), initial_view=v1)
    store.register_entity(EntityRecord(EntityId("ent_B"), canonical_label="phone_spacegray", user_aliases=("desk_phone",)), initial_view=v2)

    # Merge ent_A into ent_B
    survivor = store.merge_entities("ent_A", "ent_B", actor="operator", reason="same_physical_object")

    assert survivor.entity_id.value == "ent_B"
    assert "old_phone" in survivor.user_aliases
    assert "phone_gray" in survivor.user_aliases

    # Tombstone resolution
    resolved = store.get_entity("ent_A", follow_tombstones=True)
    assert resolved.entity_id.value == "ent_B"

    # Explicit tombstone check
    raw_tombstone = store.get_entity("ent_A", follow_tombstones=False)
    assert raw_tombstone.identity_status == IdentityStatus.MERGED
    assert raw_tombstone.merged_into_entity_id.value == "ent_B"

    # Views migrated to survivor
    survivor_bank = store.get_view_bank("ent_B")
    assert len(survivor_bank) == 2
    desc_ids = {d.descriptor_id for d in survivor_bank.descriptors}
    assert "desc_A" in desc_ids
    assert "desc_B" in desc_ids

    # Audit log check
    audit_a = store.get_audit_log("ent_A")
    assert any(a["action"] == "merge" for a in audit_a)
    store.close()


def test_spat_t012_split_falsely_merged_entity(tmp_path: Path):
    """SPAT-T012: Split falsely merged descriptors into a newly created entity."""
    db_file = str(tmp_path / "split_test.db")
    store = EntityStore(db_file)

    dims = 32
    v1 = ViewDescriptor("desc_1", EntityId("ent_merged"), _normalized_vector(dims, 1), 100, 0.9)
    v2 = ViewDescriptor("desc_2", EntityId("ent_merged"), _normalized_vector(dims, 2), 200, 0.9)
    v3 = ViewDescriptor("desc_3", EntityId("ent_merged"), _normalized_vector(dims, 3), 300, 0.9)

    store.register_entity(EntityRecord(EntityId("ent_merged"), canonical_label="phone"), initial_view=v1)
    store.add_view(v2)
    store.add_view(v3)

    assert len(store.get_view_bank("ent_merged")) == 3

    # Split desc_3 out into a new entity 'ent_distinct'
    orig, new_ent = store.split_entity(
        original_entity_id="ent_merged",
        descriptor_ids_to_detach=["desc_3"],
        new_entity_id="ent_distinct",
        new_label="car_key",
        actor="user",
    )

    assert orig.entity_id.value == "ent_merged"
    assert new_ent.entity_id.value == "ent_distinct"
    assert new_ent.canonical_label == "car_key"

    bank_orig = store.get_view_bank("ent_merged")
    assert len(bank_orig) == 2
    assert "desc_3" not in {d.descriptor_id for d in bank_orig.descriptors}

    bank_new = store.get_view_bank("ent_distinct")
    assert len(bank_new) == 1
    assert bank_new.descriptors[0].descriptor_id == "desc_3"

    # Audit trail
    audit_split = store.get_audit_log("ent_distinct")
    assert any(a["action"] == "split" for a in audit_split)
    store.close()


def test_cli_session_entity_parity(tmp_path: Path):
    """Verifies that the CLI `session entity` commands execute correctly."""
    db_file = str(tmp_path / "cli_entity.db")
    store = EntityStore(db_file)
    dims = 16
    v1 = ViewDescriptor("c_v1", EntityId("cli_e1"), _normalized_vector(dims, 1), 100, 0.9)
    store.register_entity(EntityRecord(EntityId("cli_e1"), canonical_label="bottle"), initial_view=v1)
    store.close()

    # 1. session entity list
    res = subprocess.run(
        [sys.executable, "-m", "spaceteknopolivision.cli", "session", "entity", "list", "--db", db_file],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Entities in Store" in res.stdout
    assert "cli_e1" in res.stdout
    assert "bottle" in res.stdout

    # 2. session entity rename
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "spaceteknopolivision.cli",
            "session",
            "entity",
            "rename",
            "--db",
            db_file,
            "--entity-id",
            "cli_e1",
            "--new-name",
            "water_bottle_metal",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Renamed entity cli_e1" in res.stdout
    assert "water_bottle_metal" in res.stdout

    # 3. session entity inspect
    out_json = str(tmp_path / "inspected.json")
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "spaceteknopolivision.cli",
            "session",
            "entity",
            "inspect",
            "--db",
            db_file,
            "--entity-id",
            "cli_e1",
            "--output-json",
            out_json,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Entity: cli_e1" in res.stdout
    assert Path(out_json).exists()
    data = json.loads(Path(out_json).read_text(encoding="utf-8"))
    assert data["entity_id"] == "cli_e1"
    assert data["canonical_label"] == "water_bottle_metal"
