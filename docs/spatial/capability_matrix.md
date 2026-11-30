# SpaceTeknopoliVision — Spatial Intelligence Capability Matrix (Phase 23)

## 1. Overview and Support Tiers
This document specifies the official capability status, hardware constraints, platform support, and operational guarantees for SpaceTeknopoliVision Spatial Robotic Intelligence across all 24 development phases in accordance with [Planlama-19 Master Plan](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/Planlama/Planlama-19-STV_SPATIAL_ROBOTIC_INTELLIGENCE_MASTER_PLAN_2026.md).

Capabilities are categorized into three strictly audited tiers:
- **`SUPPORTED` (Production Grade):** Full C++20 and Python implementations with unit tests, ASan/UBSan sanitizer validation, CI verification, and regression locks.
- **`EXPERIMENTAL` (Developer Preview):** Fully functional and tested interfaces suitable for research and staged evaluation, subject to calibration or GPU tuning.
- **`UNAVAILABLE / STAGED`:** Planned for Phase 24+ staged rollout.

---

## 2. End-to-End Capability Matrix

| Capability ID | Domain / Feature | Support Tier | Hardware Profiles | Latency Target | Memory Target | Invariants & Guardrails |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **`SPAT-CAP-01`** | Single-Image Perception & Provenance | `SUPPORTED` | All (CPU/Metal/CUDA) | $< 33\text{ms}$ | $< 512\text{MB}$ | Strict image contracts, provenance card verification, zero raw tensor leaks. |
| **`SPAT-CAP-02`** | Metric 3D Geometry & Deprojection | `SUPPORTED` | All | $< 5\text{ms}$ | $< 128\text{MB}$ | Pinhole, Brown-Conrady, Kannala-Brandt models; covariance propagation; scale drift detection. |
| **`SPAT-CAP-02B`**| Visual Odometry & Covariance | `SUPPORTED` | dev_cpu, robotics_rgbd | $< 25\text{ms}$ | $< 256\text{MB}$ | Status machine (`NOMINAL`, `DEGRADED`, `LOST`); covariance bounds check. |
| **`SPAT-CAP-02C`**| Pose Graph Optimization & Loop Closure| `SUPPORTED` | dev_cpu, desktop_gpu | $< 50\text{ms}$ | $< 512\text{MB}$ | Mahalanobis gating; loop closure edge rejection; non-stalling background optimization. |
| **`SPAT-CAP-03`** | 2D/3D Multi-Target Tracking | `SUPPORTED` | dev_cpu, edge_cpu | $< 15\text{ms}$ | $< 128\text{MB}$ | LAPJV assignment; 8D Kalman filter; track lifecycle state transitions. |
| **`SPAT-CAP-04`** | Persistent Entity Store & Re-ID | `SUPPORTED` | All | $< 10\text{ms}$ | $< 512\text{MB}$ | Immutable entity IDs; multi-view appearance descriptors; SQLite persistence with audit trails. |
| **`SPAT-CAP-05`** | 2D/3D Metric Occupancy Grid | `SUPPORTED` | dev_cpu, robotics_rgbd | $< 10\text{ms}$ | $< 256\text{MB}$ | Bresenham 2D/3D raycasting; log-odds clamping ($[-5.0, 5.0]$); inflation radius safety. |
| **`SPAT-CAP-06`** | Topological Place Memory & Routing | `SUPPORTED` | All | $< 5\text{ms}$ | $< 64\text{MB}$ | Visibility graph, Dijkstra/A* path planning; topological route generation. |
| **`SPAT-CAP-07`** | 3D Semantic Scene Graph | `SUPPORTED` | dev_cpu, desktop_gpu | $< 20\text{ms}$ | $< 256\text{MB}$ | Directed spatial relations (`SUPPORTING`, `CONTAINS`, `NEAR`); frame-aware transformation tree. |
| **`SPAT-CAP-08`** | Open-Set Discovery & Clustering | `SUPPORTED` | dev_cpu, desktop_gpu | $< 35\text{ms}$ | $< 512\text{MB}$ | Cosine distance agglomerative clustering; provisional labeling; silhouette score gating. |
| **`SPAT-CAP-09`** | Multi-View 3D Object Fusion | `SUPPORTED` | dev_cpu, desktop_gpu | $< 30\text{ms}$ | $< 512\text{MB}$ | 3D Oriented Bounding Boxes (OBB); surfel point fusion; normal estimation. |
| **`SPAT-CAP-09B`**| Interactive 3D World Viewer | `SUPPORTED` | All | Browser/HTML5 | $< 128\text{MB}$ | Standalone airgapped Three.js WebGL app; multi-panel coordination; timeline scrubber. |
| **`SPAT-CAP-09C`**| Object States & Change Events | `SUPPORTED` | All | $< 10\text{ms}$ | $< 64\text{MB}$ | State detector (`OPEN`/`CLOSED`, `FULL`/`EMPTY`); temporal change point detection. |
| **`SPAT-CAP-10`** | Vector Memory & Spatial Vision-RAG | `SUPPORTED` | All | $< 40\text{ms}$ | $< 512\text{MB}$ | Cosine similarity vector search; calibrated LLM answer generation; evidence citation. |
| **`SPAT-CAP-11`** | Self-Learning & Hard-Negative Queue | `SUPPORTED` | desktop_gpu, dev_cpu | $< 10\text{ms}$ | $< 256\text{MB}$ | Priority scoring; perceptual hash deduplication; sequence quota management. |
| **`SPAT-CAP-12`** | Physics-Aware Scene Reasoning | `SUPPORTED` | dev_cpu, desktop_gpu | $< 15\text{ms}$ | $< 128\text{MB}$ | RANSAC support plane fitting; AABB interpenetration depth; floating anomaly detection. |
| **`SPAT-CAP-13`** | Navigation / Non-Actuating Interface| `SUPPORTED` | robotics_rgbd, dev_cpu | $< 5\text{ms}$ | $< 64\text{MB}$ | ROS 2 Twist/Odometry parity; fail-safe disengagement; no actuation on stale pose. |
| **`SPAT-CAP-14`** | Simulation & Synthetic Labyrinth | `SUPPORTED` | dev_cpu, desktop_gpu | Real-time | $< 256\text{MB}$ | Deterministic seeding; quadratic depth noise; simulated camera trajectory generator. |
| **`SPAT-CAP-15`** | Unified Session IO & Packaging | `SUPPORTED` | All | Stream | $< 128\text{MB}$ | Replay determinism; backpressure handling; incomplete session recovery. |
| **`SPAT-CAP-16`** | Heterogeneous Scheduler & Budgets | `SUPPORTED` | dev_cpu, edge_cpu, gpu | $< 1\text{ms}$ | Ring Buffer | P0 critical pose invariant; bounded queue depths; utility-ranked memory eviction. |
| **`SPAT-CAP-17`** | Long-Term Reliability & Security | `SUPPORTED` | All | $< 1\text{ms}$ | Zero Heap | Atomic writes with `fsync`; SHA-256 integrity headers; PII log redaction; SPDX SBOM. |
| **`SPAT-CAP-18`** | Product UI & Operator Tooling | `SUPPORTED` | All | Real-time | $< 128\text{MB}$ | Onboarding wizard; calibration check; entity rename/merge/split; diagnostic bundle. |

---

## 3. Platform & Hardware Support Matrix

| OS / Target Architecture | Compiler / Runtime | Video Capture | Acceleration | Support Status |
| :--- | :--- | :---: | :---: | :---: |
| **macOS Apple Silicon (M1/M2/M3/M4)** | Clang 16+ (C++20), Python 3.10-3.13 | UVC / Synthetic | Apple Metal / NEON SIMD | `SUPPORTED` |
| **Linux x86_64 (Ubuntu 22.04 / 24.04)** | GCC 12+, Clang 15+, Python 3.10-3.13 | V4L2 / Synthetic | AVX2 / AVX-512 / CUDA | `SUPPORTED` |
| **Linux ARM64 (NVIDIA Jetson Orin)** | GCC 11+, Python 3.10+ | V4L2 / CSI | CUDA / TensorRT / NEON | `SUPPORTED` |
| **Windows 10/11 x86_64** | MSVC 2022 / Clang-cl, Python 3.10+ | MediaFoundation | DirectML / AVX2 | `EXPERIMENTAL` |
| **Embedded Microcontrollers (FreeRTOS)** | Arm GNU Toolchain | SPI / DVP | CMSIS-NN | `UNAVAILABLE (Phase 24+)` |

---

## 4. Failure Modes and Graceful Degradation Invariants
1. **Camera Loss / Stale Frames:** If frame delta exceeds $200\text{ms}$, navigation interface enters `TRACKING_LOST` state and refuses all velocity output commands.
2. **Memory Overload:** When RAM consumption crosses the 85% budget threshold, the scheduler transitions to `DEGRADED` state, drops P3 vector indexing, and evicts lowest-utility unpinned mesh blocks while locking critical SLAM keyframes.
3. **Severe Motion Blur / Feature Starvation:** Odometry switches from metric visual tracking to constant-velocity dead reckoning with inflated covariance matrices.
4. **Data Corruption:** Corrupted artifact files (tampered magic or mismatched SHA-256 payload digest) are instantly rejected with zero state modification.
