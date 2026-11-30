# ADR-0003: Session Lifecycle, Backpressure, Crash Recovery, and Deterministic Replay

- **Status:** Accepted
- **Date:** 2026-10-19
- **Plan Reference:** `Planlama/Planlama-19-STV_SPATIAL_ROBOTIC_INTELLIGENCE_MASTER_PLAN_2026.md` (Section 18, Section 20.1–20.3, Section 24 — Phase 2, Section 36 ADR #13/#14, Section 38 `SPAT-T006`/`SPAT-T021`/`SPAT-T022`)
- **Depends On:** `ADR-0001-existing-module-reuse.md`, `ADR-0002-coordinate-and-time-conventions.md`

---

## 1. Context

`SpaceTeknopoliVision` processes single photos, offline video files, synthetic/live cameras, and recorded sessions. In a spatial intelligence system:
1. Dropping a frame silently in a live queue without notifying odometry/tracking corrupts velocity estimates ($\Delta t$) and Kalman covariance propagation.
2. Unbounded queues cause out-of-memory failures under heavy 3D/neural load.
3. Disk exhaustion (`ENOSPC`) or process interruption during session recording must never corrupt the in-memory `WorldState` or leave an incomplete session falsely marked as `COMPLETED`.
4. Replaying a recorded session must reproduce the exact sequence of `FrameKey`, `Timestamp`, `CalibrationId`, `drop_count`, and `config_hash` values so downstream SLAM and entity association decisions are deterministic and auditable.

---

## 2. Decisions

### 2.1 Unified `FramePacket` Ingestion & Source Capability Registry

All input modalities (`single_image`, `video_sequence`, `live_camera`, `synthetic`, `session_replay`) implement `SpatialFrameSource` and emit Phase 1 `FramePacket` envelopes. Each source registers a `SourceCapabilities` descriptor declaring:
- `source_type`: canonical modality identifier,
- `is_live`: whether frames arrive from a real-time clock/device,
- `is_seekable`: whether random access / reset is supported,
- `provides_depth`: whether aligned depth frames are present,
- `provides_imu`: whether inertial batches are attached,
- `deterministic_timestamps`: whether replay yields bit-exact timestamps.

### 2.2 Channel-Specific Backpressure and Frame-Drop Accounting (`SPAT-T006`)

1. **Preview Queue (`preview_queue`):** Uses `BoundedFrameQueue(capacity, BackpressurePolicy.DROP_OLDEST)` so live UI/preview always displays the freshest frame without blocking capture.
2. **SLAM / Perception Input (`slam_queue`):** Tracks strict sequence continuity. Whenever a source or queue drops $k$ frames (or a timestamp jump exceeds $1.5 \times \Delta t_{\text{nominal}}$), the next delivered `FramePacket` carries `drop_count = k` and the exact measured `dt_seconds(prev)` from `Timestamp`.
3. **Cumulative Telemetry:** Both `SpatialSession` and `SessionManifest` maintain `total_frames`, `dropped_frames`, and `timestamp_gaps`.

### 2.3 Atomic Session Manifest Finalization and Crash Recovery (`SPAT-T021`)

1. **On Session Start:** `SessionRecorder` writes `manifest.json` with `status = "RUNNING"` and opens append-only `frames/index.jsonl`.
2. **During Run:** Frame metadata, pose traces (`poses/trajectory.csv`), and events (`events/events.jsonl`) are appended incrementally. If a disk write fails (`OSError` / quota exceeded, `SPAT-T021`):
   - The recorder transitions to `status = "FAILED_IO"` and records `failure_reason`,
   - Recording is disabled for subsequent frames while `WorldState` and in-memory perception continue uncorrupted,
   - The error is surfaced in `SpatialSessionUpdate.status`.
3. **On Clean Stop (`close()`):** All file handles are flushed and synced, artifact SHA-256 digests are recorded in `SessionManifest.recording_files`, and `manifest.json.tmp` is atomically renamed to `manifest.json` with `status = "COMPLETED"`.
4. **Crash / Incomplete Session Recovery:** If a process terminates before `close()`, `manifest.json` remains `"RUNNING"`. Calling `recover_incomplete_session(session_dir)` scans `frames/index.jsonl`, truncates any partial trailing line, recomputes frame/drop counts, and atomically writes `manifest.json` with `status = "INCOMPLETE_RECOVERABLE"`. Incomplete sessions are never silently marked `"COMPLETED"`.

### 2.4 Camera Disconnect and Cancellation Ownership (`SPAT-T022`)

- Both C++ `StreamCapturer` and Python `LiveCameraFrameSource` / `SpatialSession` enforce idempotent `stop()` / `close()` semantics.
- If a live camera unplugs or disconnects mid-stream (`SPAT-T022`), the source transitions to `Disconnected` state, releases device/thread handles without leaking threads, and returns an explicit `StatusCode` (`Cancelled` / `Disconnected`) so the session finalizes cleanly.

---

## 3. Consequences

- **Positive:** Single `FramePacket` pipeline across all sources; observable drop counters; crash-safe session directories; deterministic replay for Phase 5–16 benchmarks.
- **Compatibility:** Existing `VisionEngine.stream()`, `StreamCapturer`, `StreamSource`, and `BoundedFrameQueue` remain backward-compatible and power the underlying transport.
