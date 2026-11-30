"""SpaceTeknopoliVision — Phase 2 Unit & Integration Tests (Planlama-19 Faz 2).

Covers:
- `SPAT-T006`: Timestamp gap and `drop_count` propagation under `LiveCameraFrameSource` and `VideoSequenceFrameSource` backpressure
- `SPAT-T021`: Recorder disk full / `OSError` safe degradation without corrupting `WorldState`
- `SPAT-T022`: Camera hardware disconnect handling and `DISCONNECTED` manifest finalization
- Deterministic recording (`SessionRecorder`) and bit-exact replay (`SessionReplaySource`)
- Incomplete session recovery (`recover_incomplete_session`)
- Source capability registry (`SingleImageFrameSource`, `VideoSequenceFrameSource`, `LiveCameraFrameSource`, `SessionReplaySource`)
- CLI `stv session` (`record`, `replay`, `inspect`, `recover`)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from spaceteknopolivision.spatial import (
    CalibrationId,
    LiveCameraFrameSource,
    SessionManifest,
    SessionRecorder,
    SessionReplaySource,
    SessionStatus,
    SingleImageFrameSource,
    SourceCapabilityRegistry,
    SpatialSession,
    SpatialSessionConfig,
    VideoSequenceFrameSource,
    WorldState,
    recover_incomplete_session,
)
from spaceteknopolivision.video.bounded_queue import BackpressurePolicy
from spaceteknopolivision.video.stream_source import FrameMetadata


def test_source_capability_registry_and_single_image_source():
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    depth = np.ones((120, 160), dtype=np.float32) * 2.5

    src = SingleImageFrameSource(
        image=img,
        session_id="sess-single",
        calibration_id=CalibrationId("cam_main", 1),
        timestamp_ns=1_000_000_000,
        depth_buffer_m=depth,
    )
    assert src.capabilities.source_type == "single_image"
    assert not src.capabilities.supports_temporal_slam
    assert src.capabilities.provides_depth
    assert src.capabilities.deterministic_timestamps
    assert src.is_open

    pkt = src.next_packet()
    assert pkt.frame_key.sequence_id == 1
    assert pkt.drop_count == 0
    assert pkt.depth_buffer_m is not None
    assert not src.is_open

    with pytest.raises(StopIteration):
        src.next_packet()
    src.close()


def test_spat_t006_timestamp_gap_and_drop_count_propagation():
    """SPAT-T006: Inject timestamp gaps and verify drop_count & timestamp_gaps propagate into FramePacket and Manifest."""
    frames = [np.full((60, 80, 3), i, dtype=np.uint8) for i in range(6)]
    # Nominal dt at 30 fps is ~33,333,333 ns.
    # Frame 0: 0 ms
    # Frame 1: 33.3 ms (0 drops)
    # Frame 2: 133.3 ms (100 ms delta -> 2 dropped frames inferred)
    # Frame 3: 166.6 ms (0 drops)
    # Frame 4: 300.0 ms (133.3 ms delta -> 3 dropped frames inferred)
    # Frame 5: 333.3 ms (0 drops)
    timestamps_ns = [
        0,
        33_333_333,
        133_333_333,
        166_666_666,
        300_000_000,
        333_333_333,
    ]
    src = VideoSequenceFrameSource(
        frames_or_source=frames,
        session_id="sess-t006",
        fps=30.0,
        timestamps_ns=timestamps_ns,
    )

    sess = SpatialSession(
        source=src,
        config=SpatialSessionConfig(session_id="sess-t006", nominal_fps=30.0),
    )
    updates = sess.run_all()
    assert len(updates) == 6

    assert updates[0].packet.drop_count == 0
    assert updates[1].packet.drop_count == 0
    assert updates[2].packet.drop_count == 2
    assert updates[3].packet.drop_count == 0
    assert updates[4].packet.drop_count == 3
    assert updates[5].packet.drop_count == 0

    assert sess.manifest.total_frames == 6
    assert sess.manifest.dropped_frames == 5
    assert sess.manifest.timestamp_gaps == 2


def test_spat_t006_live_camera_bounded_queue_backpressure():
    """SPAT-T006: LiveCameraFrameSource with small queue capacity drops frames under backpressure and reports exact drop_count."""
    live = LiveCameraFrameSource(
        session_id="sess-live-bp",
        width=80,
        height=60,
        fps=30.0,
        max_frames=10,
        queue_capacity=2,
        backpressure_policy=BackpressurePolicy.DROP_OLDEST,
    )
    # Push 6 external frames into capacity=2 queue -> 4 oldest frames dropped
    for i in range(6):
        frame = np.full((120, 160, 3), i, dtype=np.uint8)
        ts_ns = (i + 1) * 33_333_333
        meta = FrameMetadata(
            frame_index=i + 1,
            timestamp_s=ts_ns * 1e-9,
            timestamp_ns=ts_ns,
            dt_s=1.0 / 30.0,
            width=160,
            height=120,
            channels=3,
        )
        live.push_external_frame(frame, meta)

    first_pkt = live.next_packet()
    assert first_pkt.drop_count == 4
    assert first_pkt.frame_key.sequence_id == 5  # Frames 1..4 dropped, frame 5 is oldest surviving
    live.close()


def test_spat_t021_recorder_disk_full_preserves_world_state_integrity(tmp_path: Path):
    """SPAT-T021: Simulated disk full / OSError during recording must not corrupt in-memory WorldState."""
    rec_dir = tmp_path / "session_disk_full"
    frames = [np.zeros((60, 80, 3), dtype=np.uint8) for _ in range(8)]
    src = VideoSequenceFrameSource(
        frames_or_source=frames,
        session_id="sess-t021",
    )

    cfg = SpatialSessionConfig(
        session_id="sess-t021",
        recording_dir=rec_dir,
        simulated_fail_after_frames=3,  # Fail on 4th frame (index 3)
    )
    sess = SpatialSession(source=src, config=cfg)
    updates = sess.run_all()

    # All 8 frames must be processed in-memory and WorldState must reach revision 8 without corruption
    assert len(updates) == 8
    assert sess.world_state.world_revision == 8
    assert sess.world_state.latest_pose is not None
    assert sess.world_state.latest_pose.frame_key.sequence_id == 8

    # First 3 frames succeeded on disk; frames 3..7 returned OutOfMemory recorder status
    assert updates[0].recorder_status.ok
    assert updates[2].recorder_status.ok
    assert not updates[3].recorder_status.ok

    # Manifest on disk must reflect FAILED_IO and the last consistent disk revision (3)
    disk_manifest = SessionManifest.load(rec_dir)
    assert disk_manifest.status == SessionStatus.FAILED_IO
    assert disk_manifest.total_frames == 3
    assert disk_manifest.last_consistent_world_revision == 3
    assert "No space left on device" in disk_manifest.failure_reason


def test_spat_t022_live_camera_disconnect_clean_shutdown(tmp_path: Path):
    """SPAT-T022: Simulated camera disconnect mid-stream terminates cleanly and marks manifest DISCONNECTED."""
    rec_dir = tmp_path / "session_disconnect"
    live = LiveCameraFrameSource(
        session_id="sess-t022",
        width=80,
        height=60,
        fps=30.0,
        max_frames=20,
    )
    cfg = SpatialSessionConfig(
        session_id="sess-t022",
        recording_dir=rec_dir,
    )
    sess = SpatialSession(source=live, config=cfg)
    sess.start()

    for _ in range(4):
        u = sess.step()
        assert u.packet is not None

    # Simulate physical camera disconnect mid-stream
    live.simulate_disconnect()
    u_disc = sess.step()
    assert u_disc.packet is None
    assert u_disc.source_disconnected
    assert live.is_disconnected

    sess.finalize()
    manifest = SessionManifest.load(rec_dir)
    assert manifest.status == SessionStatus.DISCONNECTED
    assert manifest.total_frames == 4
    assert sess.world_state.world_revision == 4


def test_deterministic_record_and_replay_parity(tmp_path: Path):
    """Record a session with raw frames, replay it via SessionReplaySource, and verify bit-exact WorldState parity."""
    rec_dir = tmp_path / "session_replay_test"
    rng = np.random.default_rng(123)
    frames = [rng.integers(0, 255, size=(64, 96, 3), dtype=np.uint8) for _ in range(5)]
    timestamps_ns = [0, 40_000_000, 80_000_000, 160_000_000, 200_000_000]  # 1 drop at index 3

    src = VideoSequenceFrameSource(
        frames_or_source=frames,
        session_id="sess-replay-01",
        fps=25.0,
        timestamps_ns=timestamps_ns,
    )
    cfg = SpatialSessionConfig(
        session_id="sess-replay-01",
        runtime_profile="offline_high_accuracy",
        seed=123,
        nominal_fps=25.0,
        recording_dir=rec_dir,
        save_raw_frames=True,
    )
    rec_sess = SpatialSession(source=src, config=cfg)
    rec_updates = rec_sess.run_all()
    assert len(rec_updates) == 5
    assert rec_sess.manifest.status == SessionStatus.COMPLETED

    # Replay the recorded session directory
    replay_src = SessionReplaySource(rec_dir, verify_checksums=True)
    replay_cfg = SpatialSessionConfig(
        session_id=replay_src.manifest.session_id,
        nominal_fps=replay_src.manifest.nominal_fps,
        camera_calibration_id=replay_src.manifest.camera_calibration_id,
        calibration_hash=replay_src.manifest.calibration_hash,
    )
    replay_sess = SpatialSession(source=replay_src, config=replay_cfg)
    replay_updates = replay_sess.run_all()

    assert len(replay_updates) == len(rec_updates)
    assert replay_sess.world_state.world_revision == rec_sess.world_state.world_revision
    assert replay_sess.world_state.to_dict() == rec_sess.world_state.to_dict()

    for orig_u, rep_u in zip(rec_updates, replay_updates):
        assert orig_u.packet.frame_key == rep_u.packet.frame_key
        assert orig_u.packet.drop_count == rep_u.packet.drop_count
        assert np.array_equal(orig_u.packet.pixel_buffer, rep_u.packet.pixel_buffer)


def test_incomplete_session_recovery(tmp_path: Path):
    """Simulate a process crash leaving manifest in RUNNING and a truncated trailing line in index.jsonl."""
    rec_dir = tmp_path / "session_crash"
    frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(4)]
    src = VideoSequenceFrameSource(frames_or_source=frames, session_id="sess-crash")
    cfg = SpatialSessionConfig(session_id="sess-crash", recording_dir=rec_dir)
    sess = SpatialSession(source=src, config=cfg)
    sess.start()
    sess.step()
    sess.step()
    sess.step()
    # Do NOT call finalize(); append a half-written corrupted JSON line to simulate power loss
    index_path = rec_dir / "frames" / "index.jsonl"
    with index_path.open("a", encoding="utf-8") as f:
        f.write('{"frame_key": {"corrupted_half_line": true')

    raw_manifest = SessionManifest.load(rec_dir)
    assert raw_manifest.status == SessionStatus.RUNNING

    recovered = recover_incomplete_session(rec_dir)
    assert recovered.status == SessionStatus.INCOMPLETE_RECOVERABLE
    assert recovered.total_frames == 3

    # Replay must now succeed on the recovered session
    replay_src = SessionReplaySource(rec_dir)
    replayed_packets = list(replay_src)
    replay_src.close()
    assert len(replayed_packets) == 3


def test_cli_session_record_inspect_and_replay(tmp_path: Path):
    """Verify `stv session record`, `stv session inspect`, and `stv session replay` via CLI."""
    out_dir = tmp_path / "cli_recorded_session"
    replay_json = tmp_path / "replayed_world.json"

    rec_cmd = [
        sys.executable,
        "-m",
        "spaceteknopolivision.cli",
        "session",
        "record",
        "--source",
        "synthetic",
        "--session-id",
        "cli-sess-01",
        "--frames",
        "5",
        "--output-dir",
        str(out_dir),
    ]
    res_rec = subprocess.run(rec_cmd, capture_output=True, text=True, check=True)
    assert "cli-sess-01" in res_rec.stdout
    assert (out_dir / "manifest.json").is_file()

    insp_cmd = [
        sys.executable,
        "-m",
        "spaceteknopolivision.cli",
        "session",
        "inspect",
        "--session-dir",
        str(out_dir),
    ]
    res_insp = subprocess.run(insp_cmd, capture_output=True, text=True, check=True)
    insp_data = json.loads(res_insp.stdout)
    assert insp_data["integrity_verified"] is True
    assert insp_data["manifest"]["total_frames"] == 5

    rep_cmd = [
        sys.executable,
        "-m",
        "spaceteknopolivision.cli",
        "session",
        "replay",
        "--session-dir",
        str(out_dir),
        "--output",
        str(replay_json),
    ]
    res_rep = subprocess.run(rep_cmd, capture_output=True, text=True, check=True)
    assert "Frames Replayed         : 5" in res_rep.stdout
    assert replay_json.is_file()
