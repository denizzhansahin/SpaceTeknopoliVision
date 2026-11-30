# ADR-0009: Pose Graph Optimization, Loop Closure Verification, and Map Revision Persistence

## Status
Accepted (Phase 8 — Planlama-19 Spatial & Robotic Intelligence Master Plan)

## Context
Visual odometry (Phase 7) provides high-frequency relative pose tracking between consecutive frames. However, open-loop odometry unavoidably accumulates drift over long-duration trajectories. To enable long-term multi-session autonomy, spatial memory, and accurate global navigation:
1. The robot must recognize previously visited locations (Place Recognition / Loop Detection) even after long excursions.
2. Inconsistent appearance lookalikes (e.g. repeated corridors, identical doors in apartment buildings) must **never** cause false graph mergers or catastrophic map deformation (`Planlama-19 SPAT-T015`).
3. True loop closures must trigger non-linear pose graph optimization (`Planlama-19 SPAT-T014`), distributing accumulated drift across the trajectory and strictly reducing total graph residual $\chi^2$.
4. Trajectory adjustments must emit an immutable, incremented `MapRevision` (`MapRevisionId`), computing correction delta transforms $\Delta T_i = T_i^{new} (T_i^{old})^{-1}$ and updating anchor poses of persistent 3D entities without corrupting object identities or coordinate frame semantics.
5. Suspicious or excessively deformative loop constraints must be cleanly deactivated/rolled back without data loss.
6. The entire spatial map state (keyframes, pose graph, revisions, descriptors, entity links) must be cleanly persisted to disk and restored across process restarts (`Planlama-19 SPAT-T016`).

## Decisions

### 1. SE(3) Pose Graph Representation & Formulation
- **Nodes $\mathcal{V}$:** Each node represents a keyframe pose $T_i \in SE(3)$ defined in the world frame $W$. Node 0 ($T_0$) is fixed to ground gauge freedom:
  $$\Delta \boldsymbol{\xi}_0 = \mathbf{0}$$
- **Edges $\mathcal{E}$:**
  - Sequential Odometry Edges: $(i, i+1)$ measuring relative transform $Z_{i, i+1}$ with information matrix $\Omega_{i, i+1} \in \mathbb{R}^{6 \times 6}$.
  - Loop Closure Edges: $(i, j)$ with $|i - j| \ge \Delta_{temporal}$ measuring relative transform $Z_{ij}$ with information matrix $\Omega_{ij} \in \mathbb{R}^{6 \times 6}$.
- **Error Residual in $\mathfrak{se}(3)$:**
  For predicted relative pose $\hat{Z}_{ij} = T_i^{-1} T_j$ and measurement $Z_{ij}$, the error transformation is:
  $$E_{ij} = Z_{ij}^{-1} T_i^{-1} T_j$$
  The 6D residual vector is:
  $$\mathbf{r}_{ij} = \begin{bmatrix} \mathbf{r}_{trans} \\ \mathbf{r}_{rot} \end{bmatrix} = \begin{bmatrix} R_{ij}^T (R_i^T (t_j - t_i) - t_{ij}) \\ \operatorname{Log}_{SO(3)}(R_{ij}^T R_i^T R_j) \end{bmatrix} \in \mathbb{R}^6$$
- **Objective Function with Huber Robust Kernel:**
  $$\min_{\{T_i\}} \sum_{(i,j) \in \mathcal{E}} \rho\left(\mathbf{r}_{ij}^T \Omega_{ij} \mathbf{r}_{ij}\right)$$
  where $\chi_{ij}^2 = \mathbf{r}_{ij}^T \Omega_{ij} \mathbf{r}_{ij}$ and:
  $$\rho(\chi^2) = \begin{cases} \chi^2 & \text{if } \chi^2 \le k^2 \\ 2k\sqrt{\chi^2} - k^2 & \text{if } \chi^2 > k^2 \end{cases}$$
  The effective information weight is $w_{ij} = \rho'(\chi_{ij}^2) = \min(1.0, \frac{k}{\sqrt{\chi_{ij}^2}})$.

### 2. Levenberg-Marquardt Optimization over SE(3)
- Left-multiplication perturbation update:
  $$T_i \leftarrow T_i \exp(\Delta \boldsymbol{\xi}_i)$$
- Damped normal equations solved per iteration:
  $$(H + \lambda \operatorname{diag}(H)) \Delta \boldsymbol{\xi} = \mathbf{b}$$
  where $H = \sum J_{ij}^T (w_{ij} \Omega_{ij}) J_{ij}$ and $\mathbf{b} = -\sum J_{ij}^T (w_{ij} \Omega_{ij}) \mathbf{r}_{ij}$.
- In C++20, pre-allocated fixed buffers ensure zero inner-loop heap allocations during solver iterations.

### 3. Loop Closure Detection & The SPAT-T015 Lookalike Guard
To prevent visual lookalike false merges (e.g. repeated corridors or identical door textures):
1. **Appearance Matching:** 128-dimensional L2-normalized keyframe descriptors $\mathbf{d}_i$. Cosine similarity threshold $S(i, j) \ge S_{min}$ (default 0.70).
2. **Temporal Exclusion Window:** A candidate $(i, j)$ requires $|i - j| \ge \Delta_{temporal}$ (default 5 keyframes).
3. **Ambiguity Margin Gate (SPAT-T015):** If the top-1 candidate $j_1$ and runner-up candidate $j_2$ have close similarity scores $|S(i, j_1) - S(i, j_2)| < \delta_{margin}$ (default 0.08), the candidate is classified as `AMBIGUOUS_HOLD` and rejected from graph insertion.
4. **Geometric RANSAC Verification:** 2D-3D or 3D-3D point correspondence verification. Must satisfy $N_{inliers} \ge 8$ and reprojection RMSE $< 3.0$ px.
5. **Graph Consistency Gate:** Predicted relative pose residual Mahalanobis distance $\chi^2 = \mathbf{r}_{ij}^T \Omega_{ij} \mathbf{r}_{ij}$ must be $< \chi_{max}^2$ (default 25.0). Any candidate violating topological consistency is dropped.

### 4. Map Revision Lineage & Entity Anchor Transformation
- Optimization does not rewrite historical observations in place. Instead, it commits a new `MapRevision`:
  - `MapRevisionId(map_id, revision + 1)`
  - Records `parent_revision = revision` and `reason = "loop_closure_k{i}_k{j}"`.
  - Computes delta transformations for each keyframe:
    $$\Delta T_i = T_i^{new} (T_i^{old})^{-1}$$
- When `EntityStore` is associated, 3D entity positions anchored to keyframe $K_i$ are updated via:
  $$T_{W \leftarrow O}^{new} = \Delta T_i \cdot T_{W \leftarrow O}^{old}$$
  and their `map_revision` is updated to the newly minted revision.

### 5. Rollback and Edge Deactivation
- Every loop edge contains an `is_active` flag.
- If post-optimization trajectory deformation exceeds acceptable safety thresholds ($\max \|\Delta t_i\| > \Delta_{safe}$), or if a supervisor detects an anomaly, the loop edge is deactivated (`is_active = false`), poses are restored from the previous `MapRevision`, and the graph is re-optimized.

### 6. Map Persistence (SPAT-T016)
- The `SpatialMapStore` persists the complete map package:
  - `manifest.json`: MapId, revision, sensor calibrations, units, bounds, checksum.
  - `pose_graph.json`: Nodes, odometry edges, loop closure edges, active flags.
  - `keyframes.json`: Keyframe poses, 3D landmarks, 2D feature coordinates, descriptors.
  - `map_revisions.json`: Full lineage of revision records.
  - `entities.json`: Associated entity anchors and transforms.
- Saving uses atomic write-then-rename to prevent partial file corruption on power loss. Reopening restores exact IDs and coordinates.

## Consequences
- Guarantees zero false loop merges in lookalike corridors (`SPAT-T015`).
- Reduces trajectory drift upon loop closure while maintaining continuity (`SPAT-T014`).
- Enables multi-session map reload and continued localization across process restarts (`SPAT-T016`).
- Preserves full auditability of map revisions and entity coordinate transformations.
