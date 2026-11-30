# ADR-0025: Release Gates, Staged Rollout, and Spatial Release Manifest

- **Status:** Accepted
- **Date:** 2026-10-20
- **Author:** SpaceTeknopoliVision Core Architecture Team
- **Context:** [Planlama-19 Master Plan](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/Planlama/Planlama-19-STV_SPATIAL_ROBOTIC_INTELLIGENCE_MASTER_PLAN_2026.md) (Bölüm 20, 22, 24 Faz 24, 34, 40 ve `SPAT-CAP-19`)

---

## 1. Context and Problem Statement
In complex spatial robotic perception systems spanning 24 architectural phases (geometry, visual odometry, SLAM, persistent entity memory, topological routing, scene graphs, open-set discovery, Vision-RAG, physics reasoning, and heterogeneous scheduling), deploying an unverified capability or releasing breaking changes without rigorous qualification risks silent navigation failure, memory corruption, or unsafe physical robot actuation.

To ensure that only proven capabilities become stable public API and that deployments remain fully reproducible, auditable, and resilient to regression, we require:
1. **Ten Official Spatial Release Gates:** Formal verification gates spanning clean compilation, API/ABI compatibility, numerical correctness, SLAM accuracy, identity stability, memory resilience, real-time budgets, physical safety, cybersecurity, and documentation.
2. **Staged Rollout Governor:** A policy-driven promotion mechanism categorizing features into `EXPERIMENTAL`, `BETA_CONTROLLED`, and `STABLE_RELEASE` tiers, strictly preventing the product from claiming full "robotics-ready" status if actuation and safety invariants are not satisfied.
3. **Cryptographic Spatial Release Manifest:** A tamper-evident JSON manifest recording artifact SHA-256 digests, compiler toolchains, hardware support tiers, known limitations, and explicit rollback instructions.

---

## 2. Decision Drivers
- **Zero Regression Invariant:** All 24 spatial phases must pass 100% of their unit and integration tests under AddressSanitizer and UndefinedBehaviorSanitizer before a release candidate can be signed off.
- **Fail-Safe Actuation Policy:** Under no circumstances may an actuation or velocity command be dispatched when camera tracking is `LOST`, frames are stale ($> 200\text{ms}$), or calibration is invalid.
- **Honest Capability Support Matrix:** Experimental research components must not be presented as production-grade; staging must be transparent and verifiable by automated gates.
- **Reproducible Artifact Signoff:** Every release candidate must record exact git commit SHAs, binary digests, and a clear rollback version.

---

## 3. Considered Options
- **Option A (Manual Signoff & Checklist):** Rely on human engineering leads manually checking test logs before tagging a git release.
  *Drawback:* High error rate, susceptible to unverified claims, no programmatic enforcement of safety gates in CI/CD.
- **Option B (Automated Gate Evaluator & Staged Rollout Engine - CHOSEN):**
  1. A C++20 zero-heap `ReleaseGateEvaluatorCpp` enforcing gate status tracking and promotion logic without dynamic memory allocation.
  2. A Python `SpatialReleaseGateEvaluator` executing end-to-end checks across all 10 gates with machine-readable evidence outputs.
  3. A `SpatialRolloutGovernor` evaluating eligibility for `EXPERIMENTAL`, `BETA_CONTROLLED`, and `STABLE_RELEASE` stages.
  4. A `SpatialReleaseManifestGenerator` producing `spatial_release_manifest.json` and cryptographic evidence bundles.

---

## 4. The 10 Spatial Release Gates Specification

| Gate ID | Name | Objective & Acceptance Invariant | Evidence Artifact |
| :--- | :--- | :--- | :--- |
| **`GATE_BUILD`** | Clean Build & Sanitizers | Clean build of `libstv_core.a` and all C++ unit tests; zero leaks and zero UB under ASan + UBSan. | `artifacts/baseline/test_results/cpp_sanitizer_tests.json` |
| **`GATE_API`** | API Contracts & CI Examples | Python and C++ public APIs validated; all 5 examples in `examples/spatial/` pass in CI. | `tests/python/test_spatial_examples_phase23.py` |
| **`GATE_NUMERICS`** | Numerical & Geometric Invariants | SE(3) group properties, metric depth deprojection, and camera intrinsics covariance pass. | `tests/cpp/test_spatial_geometry_phase3.cpp` |
| **`GATE_SLAM`** | Odometry & Mapping Accuracy | ATE and RPE within threshold; graceful degradation on textureless walls and loop closure validation. | `tests/python/test_spatial_vo_phase7.py`, `test_spatial_pose_graph_phase8.py` |
| **`GATE_IDENTITY`** | Multi-Instance Identity Stability | Same-class $N$-instance separation, ambiguity margins, and persistent Re-ID across restarts. | `tests/python/test_spatial_entity_phase6.py`, `test_spatial_object_3d_phase13.py` |
| **`GATE_MEMORY`** | Crash Resilience & Storage | Atomic write with `fsync`, SHA-256 integrity header validation, and orphan `.tmp` recovery. | `tests/python/test_spatial_reliability_phase22.py` |
| **`GATE_REALTIME`** | Latency Budgets & QoS | Bounded queues ($N \le 16$), P0 critical pose non-stall invariant, and utility-ranked memory eviction. | `tests/cpp/test_spatial_performance_phase21.cpp` |
| **`GATE_SAFETY`** | Safe Disengagement & Actuation | Zero actuation on stale/lost/invalid pose; fail-safe emergency disengagement verified. | `tests/cpp/test_spatial_navigation_phase19.cpp` |
| **`GATE_SECURITY`** | License, SBOM & Privacy | SPDX 2.3 SBOM compliance, zero GPL/AGPL contagion, and automated PII log sanitization. | `spdx_sbom.json`, `test_spatial_reliability_phase22.py` |
| **`GATE_DOCS`** | Synchronized Documentation | Capability matrix, quickstart tutorial, and known limitations synchronized with codebase. | `docs/spatial/capability_matrix.md`, `quickstart_tutorial.md` |

---

## 5. Staged Rollout Policy & Promotion Criteria
1. **`EXPERIMENTAL` Stage:**
   - Feature is functional and unit-tested; may have performance or environmental constraints.
   - Feature flags default to `OFF`.
2. **`BETA_CONTROLLED` Stage:**
   - Passes `GATE_BUILD`, `GATE_API`, `GATE_NUMERICS`, `GATE_MEMORY`, and `GATE_SECURITY`.
   - Deployed in controlled field testbeds with active telemetry and soak monitoring.
3. **`STABLE_RELEASE` Stage:**
   - Must pass all 10 release gates with zero blocking failures.
   - For any robotic actuation feature, `GATE_SAFETY` and `GATE_REALTIME` must strictly be `PASSED`.

---

## 6. Consequences
- **Positive:**
  - Automated, objective, and auditable release qualification.
  - Guarantees zero regression across all 24 spatial phases.
  - Enforces safe, responsible robotics readiness declarations.
  - Reproducible release packages with cryptographic digests and rollback targets.
- **Negative / Constraints:**
  - Gate evaluation requires complete test suite execution (~1-2 minutes in CI).
