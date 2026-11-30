# ADR-0013: Open-Set Unknown Object Discovery, Calibrated Novelty Scoring, and Provisional Entity Clustering

## Status
Accepted

## Context
Under Planlama-19 Section 11 (Nesne algılama, segmentasyon ve bilinmeyen nesne keşfi), Section 24 (Faz 12: Open-set unknown object discovery), and `SPAT-CAP-09`, SpaceTeknopoliVision requires a systematic, hallucination-resistant pipeline to discover previously unencountered physical object categories and instances.

Key technical and operational challenges:
1. **Closed-Set Classification Pitfalls:**
   - Standard object detectors with fixed softmax heads force every region proposal into a known class (e.g., misclassifying an antique radio as a "television" or "microwave"), or silently drop it as background.
   - The system must explicitly separate:
     a) *Category Recognition:* matching against known vocabulary;
     b) *Instance Segmentation/Objectness:* determining if a pixel region is a coherent 3D physical object candidate regardless of class;
     c) *Persistent Entity Recognition:* matching an observation to an existing physical instance in memory or creating a provisional entry.
2. **Quality Gating Before Memory Allocation:**
   - Noisy, heavily blurred, or low-contrast background clutter must not allocate entity records. An explicit objectness quality gate (evaluating foreground-background contrast, edge sharpness, and minimal spatial surface area) is required.
3. **Calibrated Novelty Scoring:**
   - Novelty is measured using distance to known class prototype vectors $\mu_k$:
     $$s_{\text{novelty}} = 1.0 - \max_k \frac{\mathbf{z}^T \mu_k}{\|\mathbf{z}\|_2 \|\mu_k\|_2 + \epsilon}$$
   - Observations scoring above calibrated threshold $\tau_{\text{novelty}}$ are designated unknown object candidates.
4. **Provisional Entity Allocation Without Semantic Invention:**
   - When an unknown object is confirmed, it is assigned a typed immutable ID (e.g., `ent_novel_0001`), labeled `new_object_N`, and marked with `identity_status = IdentityStatus.Provisional` and `class_hypotheses = [{"label": "unknown", "probability": 1.0}]`.
   - The system NEVER invents an ungrounded semantic class name.
5. **Multi-View Deduplication & Ambiguity Margin:**
   - A robot viewing an unknown object across 60 frames must not spawn 60 separate `new_object` entries.
   - Successive observations are clustered using a composite metric:
     $$D(v_i, v_j) = w_{\text{spatial}} \|\mathbf{p}_i - \mathbf{p}_j\|_2 + w_{\text{appearance}} (1 - \cos(\mathbf{z}_i, \mathbf{z}_j))$$
   - Candidates falling within the ambiguity margin of two provisional entities are held in `IdentityDecisionState.AmbiguousHold` to prevent false merges.
6. **User Rename Loop & Entity ID Immutability:**
   - When a human user labels an unknown object (e.g., "vintage_radio"), `entity_id` remains strictly immutable.
   - The new name is recorded in `user_aliases`, status transitions to `Confirmed`, and provenance is preserved in the audit trail.

## Decision

We establish the Open-Set Unknown Object Discovery architecture with C++20 acceleration kernels and a Python lifecycle orchestrator:

1. **Objectness Quality Gate:**
   - Evaluates foreground variance, edge gradient magnitude, and minimum pixel/metric area.
   - Rejects ungrounded or degenerate proposals before embedding inference.

2. **Prototype Bank & Novelty Engine:**
   - Maintains normalized class prototypes $\mu_k \in \mathbb{R}^D$.
   - Computes cosine distance and Mahalanobis statistical distance.
   - Gating logic:
     - $s_{\text{novelty}} \le \tau_{\text{known}}$: Candidate routed to standard closed-set entity matching (Faz 6).
     - $s_{\text{novelty}} \ge \tau_{\text{novelty}}$: Candidate promoted to open-set bootstrapper.

3. **MultiViewClusterer (Faz 12 Deduplication):**
   - Maintains active provisional cluster representatives.
   - Clusters observations within spatial radius $R \le 0.30\text{ m}$ and cosine distance $\le 0.25$ into the same provisional entity.
   - Updates `MultiViewBank` with diverse viewing angles.

4. **UnknownObjectBootstrapper Lifecycle:**
   - Creates provisional records in `EntityStore`.
   - Manages user rename/alias actions with immutable `entity_id`.
   - Promotes `identity_status` from `Provisional` to `Confirmed`.

5. **C++20 Zero-Heap Acceleration:**
   - Implemented in `core_cpp/include/stv/memory/open_set_discovery.hpp` and `core_cpp/src/memory/open_set_discovery.cpp`.
   - Evaluates prototype novelty, contour quality, and cluster affinity with zero heap allocation during per-frame loops.

6. **Tooling & CLI:**
   - Exposed through `stv session entity discover`, `stv session entity cluster`, and `stv session entity rename`.
   - Verified via unit test suites and `tools/audit_spatial_phase0.py`.
