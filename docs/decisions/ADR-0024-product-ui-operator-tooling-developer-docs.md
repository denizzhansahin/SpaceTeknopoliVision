# ADR-0024: Product UI, Operator Tooling, and Developer Docs

- **Status:** Accepted
- **Date:** 2026-10-20
- **Author:** SpaceTeknopoliVision Core Architecture Team
- **Context:** [Planlama-19 Master Plan](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/Planlama/Planlama-19-STV_SPATIAL_ROBOTIC_INTELLIGENCE_MASTER_PLAN_2026.md) (Bölüm 20, 22, 24 Faz 23, 34, 40 ve `SPAT-CAP-18`)

---

## 1. Context and Problem Statement
In real-world robotic deployments, spatial intelligence systems cannot be operated exclusively through low-level terminal debugging or ad-hoc custom Python scripts. Robotic operators, system integrators, and developers require:
1. **Onboarding & Calibration Quality Gate:** An automated sanity checker that validates camera intrinsics, distortion models, baseline, and depth metric bounds before launching SLAM or spatial perception, providing actionable remediation steps on failure.
2. **Unified Operator Console:** An interactive, single-pane-of-glass interface combining 2D live video stream overlays, 3D metric trajectories, occupancy grid / topological maps, entity inspection, and scene graph relations without requiring external cloud or heavy web frameworks.
3. **Reversible Human-in-the-Loop Disambiguation:** Ergonomic operator tools to inspect entities, correct misclassifications (rename), merge split entities, or split mistakenly lumped entities, while strictly preserving historical observation integrity and immutable audit trails.
4. **Temporal Event Playback & Visual Evidence Scrubber:** Ability to step through time-series events (e.g., object state transitions, zone containment changes) and immediately retrieve synchronized camera poses and cropped image evidence.
5. **PII-Sanitized Diagnostic Bundle:** A single command to package host specs, git commit SHA, active hardware profile, calibration, last $N$ latency/queue telemetry records, memory soak slope, and PII-redacted logs into a clean diagnostic `.zip` archive for field troubleshooting.
6. **Developer Experience & Public API Verification:** Canonical documentation, an honest capability support matrix (`SUPPORTED`, `EXPERIMENTAL`, `UNAVAILABLE`), and runnable Python/C++ examples guaranteed by CI tests.

---

## 2. Decision Drivers
- **Zero Heavy Web Frameworks:** The operator console must run in airgapped, resource-constrained robotic computers without Node.js, Flask, or FastAPI overhead.
- **Replay Safety & Observation Invariance:** When an operator renames, merges, or splits entities, original sensor observations and timestamps must never be destroyed. Merged entities retain forward pointers (`merged_into_id`), and all actions must be logged in `audit_trail.jsonl`.
- **Privacy by Design:** Diagnostic bundles must never leak IP addresses, secret tokens, emails, phone numbers, or unredacted raw tensor pixels.
- **Continuous Documentation Parity:** Code examples in documentation must be executed in CI to prevent bitrot.

---

## 3. Considered Options
- **Option A (External Heavy Stack):** Use Electron or a React/FastAPI stack for the UI.
  *Drawback:* Adds hundreds of megabytes of dependencies, requires Node.js and npm in deployment environments, violates zero-external-CV and lightweight edge deployment requirements.
- **Option B (STV Native Lightweight Architecture - CHOSEN):**
  1. Standard-library Python `http.server` with local JSON REST endpoints serving a self-contained WebGL/HTML5 single-page application.
  2. High-level `EntityOperator` wrapping `EntityStore` with transaction-safe rename, merge, and split operations.
  3. `CalibrationChecker` assessing intrinsics sanity and returning actionable CLI guidance.
  4. `DiagnosticBundleGenerator` leveraging Faz 22's `LogRedactor` to produce compliant zip archives.
  5. C++20 zero-heap bridge (`CalibrationValidatorCpp`, `EntityAuditTrackerCpp`, `DiagnosticSamplerCpp`).

---

## 4. Key Invariants and Contracts

### 4.1 Calibration Sanity Invariant
A camera calibration is deemed `VALID` if and only if:
- Focal lengths: $f_x > 0$, $f_y > 0$, and $|f_x - f_y| / \max(f_x, f_y) \le 0.15$ (unless anamorphic).
- Principal point: $0.15 \cdot W \le c_x \le 0.85 \cdot W$ and $0.15 \cdot H \le c_y \le 0.85 \cdot H$.
- Depth range: $0.05\text{m} \le z_{\min} < z_{\max} \le 100\text{m}$ with valid scale factor ($> 0$).
- If validation fails, status must be `INVALID_INTRINSICS` or `WARNING_LOW_RES` with explicit remediation action (e.g. `stv calibrate pinhole --pattern checkerboard`).

### 4.2 Entity Disambiguation Semantics
- **Rename:** Adds new alias, updates canonical label, sets `audit_action="RENAME"`.
- **Merge:** Source entity status becomes `MERGED`, `merged_into_id` is set to target entity ID. Source view descriptors remain linked to source ID for historical provenance.
- **Split:** Specified view IDs or observations are detached into a newly spawned entity with provisional status, recording a `SPLIT` audit log.

### 4.3 Diagnostic Archive Structure
```text
stv_diagnostic_<timestamp>/
  manifest.json         # Metadata, SHA-256 digests, bundle version
  system_info.json      # OS, kernel, CPU, RAM, GPU/Metal, Python/C++ compiler
  profile_config.json   # Active hardware profile & budget parameters
  calibration.json      # Camera intrinsics and validation status
  telemetry_recent.json # Latency, queue depth, QoS states
  soak_summary.json     # RSS slope dM/dt, peak memory
  logs/
    session.log         # Redacted via LogRedactor (zero PII)
    audit_trail.jsonl   # Sanitized audit events
```

---

## 5. Consequences
- **Positive:**
  - Complete operator autonomy without ad-hoc scripts.
  - Zero added third-party dependencies (100% native Python stdlib and C++20).
  - Safe, reversible human-in-the-loop disambiguation with audit trails.
  - Verifiable public API examples executed in automated CI test runs.
- **Negative / Constraints:**
  - Local HTTP server must handle port conflicts gracefully.
  - Web UI relies on modern HTML5/Canvas/WebGL supported by all standard browsers.
