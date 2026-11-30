# ADR-0010: 2D/2.5D Occupancy Grid, 3D Voxel Map, Traversability and Metric Spatial Layer

## Status
Accepted

## Context
In SpaceTeknopoliVision (STV) Planlama-19 (Section 8, Section 24 Faz 9, and `SPAT-CAP-06`), downstream robotic systems require a metric, navigable spatial representation generated from visual odometry / SLAM trajectories and depth sensors.
A single 3D representation cannot optimally satisfy every planning and navigation requirement:
- Navigable path planning requires 2D/2.5D clearance and traversability.
- Volumetric collision avoidance and 3D manipulation require 3D voxel occupancy.
- Real-time performance requires bounded memory budgets and zero-heap inner raycasting loops.

Crucially, Planlama-19 Section 8.1 dictates:
> "Ray'de engelden önceki hücre free evidence, ölçüm ucundaki voxel occupied evidence alır... `unknown` cell'i `free` ile birleştirmeyin; keşfedilmemiş yer 'boş' değildir."

Furthermore, Section 8.3 mandates:
> "Bu yüzden `MapBudget` max bytes, max voxels, tile eviction ve downsample policy taşımalıdır. Sparse map'i limitsiz bellekle büyütmek kabul edilemez."

## Decision Drivers
1. **Strict Tri-State Invariant (`unknown != free`):** Unobserved space must remain strictly distinct from free traversable space. Collapsing unknown into free leads to catastrophic robot collisions in unexplored areas.
2. **Log-Odds Bayesian Updating:** Cells maintain log-odds $L = \log \frac{P}{1 - P}$, supporting incremental evidence accumulation, saturation clipping to prevent numerical instability, and confidence-weighted depth sensor integration.
3. **2.5D Elevation & Traversability:** Real environments are not flat. Each cell tracks elevation mean, variance, and surface slope $\theta_{slope} = \arctan \sqrt{(\partial z/\partial x)^2 + (\partial z/\partial y)^2}$ to classify cells into `TRAVERSABLE`, `OBSTACLE`, `ROUGH`, or `STEP_BLOCKED`.
4. **ESDF Obstacle Clearance:** Path planners need fast lookup of Euclidean distance to the nearest obstacle $d_{obs}(x, y)$ to enforce robot footprint inflation.
5. **Bounded MapBudget for 3D Voxels:** 3D sparse voxel mapping must enforce strict memory budgets (max MB, max voxels) with LRU tile eviction to prevent unbounded memory growth.
6. **Zero-Heap C++20 Inner Loop:** Fast Bresenham raycasting and cell updates must not perform heap allocations during rasterization.
7. **Static vs. Dynamic Separation:** Dynamic objects detected in Phase 5 tracking must be isolated from static environmental architecture.

## Decision

### 1. Log-Odds Formulations and Clipping
Each 2D grid cell $(x, y)$ stores a 32-bit floating-point log-odds value $L$:
$$L_{new} = \operatorname{clip}\left(L_{old} + \ell(z) - L_0, L_{min}, L_{max}\right)$$
where:
- Initial log-odds: $L_0 = 0.0$ ($P = 0.5$, `UNKNOWN`).
- Free update increment: $\ell_{free} = -0.4$.
- Occupied update increment: $\ell_{occ} = +0.85$.
- Clamping limits: $L_{min} = -4.0$, $L_{max} = 4.0$.
- Probability conversion: $P = 1.0 / (1.0 + \exp(-L))$.
- Classification thresholds:
  - $P < 0.35$ ($L < -0.62$): `FREE`
  - $P > 0.65$ ($L > 0.62$): `OCCUPIED`
  - $0.35 \le P \le 0.65$: `UNKNOWN`

### 2. Fast 2D Bresenham Raycasting
For each range measurement $(\rho, \theta)$ or depth pixel transformed to sensor origin $(x_0, y_0)$ and endpoint $(x_1, y_1)$:
- Cells along the ray from origin up to the cell before $(x_1, y_1)$ receive $\ell_{free} \cdot c$, where $c \in [0, 1]$ is sensor confidence.
- If the ray hit a valid physical surface within $r_{max}$, cell $(x_1, y_1)$ receives $\ell_{occ} \cdot c$.
- Cells beyond $(x_1, y_1)$ remain completely untouched (`UNKNOWN`).

### 3. 2.5D Elevation and Traversability
Cells store:
- $\bar{z}$: Welford running average of elevation.
- $\sigma_z^2$: Running variance of elevation.
- Surface slope:
  $$\theta_{slope} = \arctan \sqrt{\left(\frac{z_{i+1, j} - z_{i-1, j}}{2r}\right)^2 + \left(\frac{z_{i, j+1} - z_{i, j-1}}{2r}\right)^2}$$
- Classification:
  - $\theta_{slope} > \theta_{max}$ (e.g. $25^\circ$): `OBSTACLE` / `STEEP`
  - Step height $|\Delta z| > h_{step\_max}$ (e.g. $0.15\text{ m}$): `STEP_BLOCKED`
  - $\sigma_z > \sigma_{rough\_max}$: `ROUGH`
  - Otherwise: `TRAVERSABLE`

### 4. Euclidean Signed Distance Field (ESDF)
A 2D Euclidean Distance Transform calculates for every free cell the exact distance to the nearest occupied obstacle:
$$d_{obs}(x, y) = \min_{(x', y') \in \text{Occupied}} \sqrt{(x - x')^2 + (y - y')^2} \cdot r$$
Clearance penalty:
$$C_{clear}(x) = \frac{\lambda}{\max(d_{obs}(x) - r_{robot}, \epsilon)}$$

### 5. Sparse 3D Voxel Map and MapBudget
The 3D volumetric space is partitioned into $16 \times 16 \times 16$ voxel tiles. A global `MapBudget` enforces:
- `max_memory_mb`: default 50 MB.
- `max_voxels`: default 250,000 voxels.
- When budget is reached, tiles furthest from the active camera trajectory or least recently updated (`LRU`) are evicted or downsampled.

### 6. Map Lineage and Revision Tracking
Occupancy maps store `map_id`, `map_revision: MapRevisionId`, resolution ($r$), origin $(x_{orig}, y_{orig})$, and bounding box. When a loop closure event bumps revision from $r$ to $r+1$, submap tiles are tagged with the new revision.

## Consequences

### Positive
- Strict prevention of false free-space assumptions: robots will not blindly plan paths through unobserved glass, dropoffs, or unmapped voids.
- Memory safety: `MapBudget` guarantees bounded RAM consumption even during 4-hour or multi-room mapping sessions.
- High computational throughput: C++20 zero-heap raycasting enables real-time 30 Hz map updates.
- Downstream integration: Direct compatibility with A* routing, topological place recognition (Faz 10), and 3D scene graphs (Faz 11).

### Negative / Trade-offs
- Tri-state representation requires slightly more complex planner logic than binary free/occupied grids (planners must handle unknown space exploration vs obstacle avoidance explicitly).
