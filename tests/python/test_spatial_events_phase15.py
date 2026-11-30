"""Unit tests for Phase 15: Object States, Change Points and Event History.

Conforms to Planlama-19 Section 2.5 Senaryo E, Section 15, Section 24 Faz 15 & ADR-0016:
- SPAT-T019: Screen state changes on same phone -> event added; entity does NOT fork (entity_id unchanged);
- Crop change detection (photometric, edge/structure, text difference);
- HMM state transition with temporal damping;
- Transient glare and flicker rejection (sustainable window);
- Calibrated event wording: states UI evidence, not an unobserved physical fact;
- SQLite persistence (entity_states, entity_events) and CLI commands.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
import numpy as np
import pytest

from spaceteknopolivision.spatial.contracts import (
    EntityId,
    EntityRecord,
    IdentityStatus,
)
from spaceteknopolivision.spatial.entities.store import EntityStore
from spaceteknopolivision.spatial.events import (
    CropChangeDetector,
    DisplayState,
    EventRecord,
    EventType,
    ObjectStateEngine,
    StateRecord,
    StateTransitionFilter,
    generate_calibrated_wording,
)


def test_calibrated_wording_principle():
    wording_no_text = generate_calibrated_wording(EventType.STATE_CHANGED, DisplayState.SCREEN_ON_UNKNOWN)
    assert "Model observed visual UI evidence" in wording_no_text
    assert "not an unobserved physical real-world fact" in wording_no_text

    wording_with_text = generate_calibrated_wording(
        EventType.INCOMING_CALL_CANDIDATE,
        DisplayState.INCOMING_CALL_CANDIDATE,
        ocr_text="Annem",
    )
    assert "Annem" in wording_with_text
    assert "INCOMING_CALL_CANDIDATE" in wording_with_text
    assert "display patterns" in wording_with_text
    assert "not an unobserved physical real-world fact" in wording_with_text


def test_crop_change_metrics_and_glare():
    detector = CropChangeDetector(change_threshold=0.08, glare_threshold=0.35)

    black = np.zeros((64, 64, 3), dtype=np.uint8) + 10
    active = np.zeros((64, 64, 3), dtype=np.uint8) + 10
    active[20:50, 20:50, 1] = 220  # Green block

    m = detector.compute_change(black, active, prev_text="", curr_text="Incoming Call")
    assert m.pixel_diff > 0.05
    assert m.structure_diff > 0.005
    assert m.text_diff > 0.5
    assert m.composite_score > 0.05
    assert m.is_glare_corrupted is False
    assert detector.is_change_candidate(m) is True

    # Saturated glare image
    glare = np.ones((64, 64, 3), dtype=np.uint8) * 250
    m_glare = detector.compute_change(black, glare)
    assert m_glare.is_glare_corrupted is True
    assert m_glare.glare_ratio > 0.80


def test_glare_spike_flicker_rejection():
    """Single-frame glare flash does NOT permanently flip state away from SCREEN_OFF."""
    filt = StateTransitionFilter(initial_state=DisplayState.SCREEN_OFF, sustained_window=2)

    # Frame 1: Glare flash
    state1, conf1, changed1 = filt.update(mean_brightness=0.95, is_glare_corrupted=True)
    # Gated by sustained window -> current confirmed state remains SCREEN_OFF
    assert state1 == DisplayState.SCREEN_OFF
    assert changed1 is False

    # Frame 2: Back to normal dark screen
    state2, conf2, changed2 = filt.update(mean_brightness=0.05, is_glare_corrupted=False)
    assert state2 == DisplayState.SCREEN_OFF
    assert changed2 is False


def test_spat_t019_screen_state_change_without_fork(tmp_path: Path):
    """SPAT-T019: Screen state changes on same phone -> event added; phone entity does NOT fork."""
    db_file = tmp_path / "phone_events.db"
    store = EntityStore(str(db_file))

    # 1. Register a physical phone entity
    eid = EntityId("phone_alpha")
    rec = EntityRecord(
        entity_id=eid,
        canonical_label="iPhone 15",
        identity_status=IdentityStatus.CONFIRMED,
    )
    store.register_entity(rec)

    # Verify initially 1 entity
    assert len(store.list_entities()) == 1

    engine = ObjectStateEngine()

    # Step A: Phone on table with dark screen (SCREEN_OFF)
    crop_dark = np.zeros((64, 64, 3), dtype=np.uint8) + 12
    st_a, conf_a, ev_a = engine.process_observation(
        entity_id="phone_alpha",
        crop=crop_dark,
        timestamp_ns=1_000_000_000,
        frame_idx=10,
        store=store,
    )
    assert st_a == DisplayState.SCREEN_OFF

    # Step B: Incoming call screen appears with caller name 'Annem' (sustained over consecutive video frames)
    crop_call = np.zeros((64, 64, 3), dtype=np.uint8) + 30
    crop_call[20:55, 20:55, 1] = 220  # Green accept button
    crop_call[10:20, 10:50, :] = 240  # Text region

    # Consecutive observations of call
    engine.process_observation(
        entity_id="phone_alpha",
        crop=crop_call,
        timestamp_ns=1_033_333_333,
        frame_idx=11,
        ocr_text="Annem Calling",
        has_call_ui_hints=True,
        store=store,
    )
    engine.process_observation(
        entity_id="phone_alpha",
        crop=crop_call,
        timestamp_ns=1_066_666_666,
        frame_idx=12,
        ocr_text="Annem Calling",
        has_call_ui_hints=True,
        store=store,
    )
    # Third observation confirms sustained change
    st_b, conf_b, ev_b = engine.process_observation(
        entity_id="phone_alpha",
        crop=crop_call,
        timestamp_ns=1_100_000_000,
        frame_idx=13,
        ocr_text="Annem Calling",
        has_call_ui_hints=True,
        store=store,
    )

    assert st_b == DisplayState.INCOMING_CALL_CANDIDATE
    assert ev_b is not None
    assert ev_b.event_type == EventType.INCOMING_CALL_CANDIDATE.value
    assert "Annem Calling" in ev_b.calibrated_wording
    assert "not an unobserved physical real-world fact" in ev_b.calibrated_wording

    # CRITICAL CHECK FOR SPAT-T019:
    # 1. Total entities in database MUST REMAIN EXACTLY 1!
    all_ents = store.list_entities()
    assert len(all_ents) == 1
    assert all_ents[0].entity_id.value == "phone_alpha"
    assert all_ents[0].canonical_label == "iPhone 15"
    assert all_ents[0].object_state.get("state") == DisplayState.INCOMING_CALL_CANDIDATE.value

    # 2. State history must record both states
    hist = store.get_state_history("phone_alpha")
    assert len(hist) == 2
    assert hist[0]["state_name"] == DisplayState.SCREEN_OFF.value
    assert hist[0]["valid_to_ns"] is not None  # Successfully closed
    assert hist[1]["state_name"] == DisplayState.INCOMING_CALL_CANDIDATE.value
    assert hist[1]["valid_to_ns"] is None      # Currently active

    # 3. Events table must contain the candidate event
    events = store.get_event_history("phone_alpha")
    assert len(events) == 1
    assert events[0]["event_type"] == EventType.INCOMING_CALL_CANDIDATE.value
    assert events[0]["prior_state"] == DisplayState.SCREEN_OFF.value
    assert events[0]["new_state"] == DisplayState.INCOMING_CALL_CANDIDATE.value
    assert "Annem Calling" in events[0]["evidence"]["ocr_text"]


def test_sqlite_persistence_states_and_events(tmp_path: Path):
    db_file = tmp_path / "test_store.db"
    store = EntityStore(str(db_file))

    eid = EntityId("device_99")
    rec = EntityRecord(entity_id=eid, canonical_label="Tablet")
    store.register_entity(rec)

    s1 = StateRecord(
        entity_id="device_99",
        state_name="SCREEN_OFF",
        probability=0.95,
        confidence=0.90,
        valid_from_ns=1000,
    )
    store.record_state(s1)

    s2 = StateRecord(
        entity_id="device_99",
        state_name="NOTIFICATION_ACTIVE",
        probability=0.88,
        confidence=0.85,
        valid_from_ns=2000,
    )
    store.record_state(s2)

    current = store.get_current_state("device_99")
    assert current is not None
    assert current["state_name"] == "NOTIFICATION_ACTIVE"
    assert current["valid_from_ns"] == 2000

    ev = EventRecord(
        event_id="evt_001",
        entity_id="device_99",
        event_type="NOTIFICATION_APPEARED",
        timestamp_ns=2000,
        confidence=0.85,
        prior_state="SCREEN_OFF",
        new_state="NOTIFICATION_ACTIVE",
        change_score=0.22,
        evidence={"badge": 1},
    )
    store.record_event(ev)

    ev_list = store.get_event_history("device_99")
    assert len(ev_list) == 1
    assert ev_list[0]["event_id"] == "evt_001"
    assert ev_list[0]["event_type"] == "NOTIFICATION_APPEARED"


def test_cli_state_and_event_commands(tmp_path: Path):
    db_file = tmp_path / "cli_states.db"
    store = EntityStore(str(db_file))
    eid = EntityId("phone_cli")
    rec = EntityRecord(entity_id=eid, canonical_label="Pixel 9")
    store.register_entity(rec)
    store.close()

    out_detect = tmp_path / "out_detect.json"
    out_events = tmp_path / "out_events.json"
    out_hist = tmp_path / "out_hist.json"

    import sys
    python_bin = sys.executable

    # 1. session entity state-detect
    res = subprocess.run(
        [
            python_bin, "-m", "spaceteknopolivision.cli", "session", "entity", "state-detect",
            "--db", str(db_file),
            "--entity-id", "phone_cli",
            "--image", "synthetic",
            "--ocr-text", "Incoming Call from Alice",
            "--timestamp-ns", "1000000000",
            "--output-json", str(out_detect),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert out_detect.exists()
    assert "Entity State Detection: phone_cli" in res.stdout

    # 2. session entity list-events
    res = subprocess.run(
        [
            python_bin, "-m", "spaceteknopolivision.cli", "session", "entity", "list-events",
            "--db", str(db_file),
            "--entity-id", "phone_cli",
            "--output-json", str(out_events),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert out_events.exists()
    assert "Entity Events History" in res.stdout

    # 3. session entity state-history
    res = subprocess.run(
        [
            python_bin, "-m", "spaceteknopolivision.cli", "session", "entity", "state-history",
            "--db", str(db_file),
            "--entity-id", "phone_cli",
            "--output-json", str(out_hist),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert out_hist.exists()
    assert "State Transitions: phone_cli" in res.stdout
