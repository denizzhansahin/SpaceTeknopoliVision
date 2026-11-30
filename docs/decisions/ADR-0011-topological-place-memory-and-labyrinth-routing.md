# ADR-0011: Topological Place Memory, Place Recognition, and Labyrinth Return Routing

## Status
Accepted

## Context
Under Planlama-19 Section 2.1 (Scenario A: Learning and Returning in a Labyrinth), Section 9 (Topological Navigation Memory), Section 24 (Phase 10), and Section 27.4, SpaceTeknopoliVision requires a global topological graph layer in addition to metric mapping (Occupancy Grid / Voxel Map).

In a complex or labyrinthine environment (such as multi-corridor office floors, warehouses, or underground passages):
1. **Metric Map Alone Is Insufficient:** While a 2D/3D occupancy grid answers "Where are the physical obstacles in metric space?", it does not provide semantic spatial topology: "Which corridor connects Room 4 to Junction 2?", "Is this pathway an open thoroughfare or a dead-end?".
2. **Reversing Recent Actions Fails:** Memorizing only recent reactive action commands (e.g. `[turn_left, go_straight, turn_right]`) is brittle; after visiting multiple loops or exploring deep branches, actions are forgotten, localization drifts, or paths become dynamically blocked.
3. **Repeated Lookalike Environments:** Symmetric corridors or repeated junctions cause false loop closures and premature place merges if conditioned purely on appearance. A strict multi-hypothesis policy must preserve ambiguity until topological or metric evidence disambiguates candidates.
4. **Dynamic Edge Blocking:** When a doorway is closed or a path is obstructed, the topological router must mark the edge as blocked and compute an alternative loop detour without invalidating the rest of the environmental graph.

## Decision
We establish the Topological Place Memory architecture with both high-performance C++20 and Python layers:

1. **Place Node Schema (`PlaceNode`):**
   - `id`: Unique identifier (e.g., `Place_01`, `Junction_Alpha`, `Room_4`).
   - `place_type`: Enum `PlaceType` (`START`, `JUNCTION`, `CORRIDOR`, `ROOM`, `DOORWAY`, `DEAD_END`).
   - `pose_xy`: Metric 2D position in world coordinate frame $(x, y)$.
   - `covariance_xy`: Metric position uncertainty $(\sigma_x^2, \sigma_y^2)$.
   - `visits`: Integer count of visits.
   - `semantic_label`: Provisional human-facing alias (e.g. "bathroom", "kitchen", "server_room").
   - `descriptor`: Appearance embedding (from visual place descriptor).
   - `confidence`: Confidence score in $[0.0, 1.0]$.

2. **Passage Edge Schema (`PassageEdge`):**
   - `edge_id`: Unique identifier (e.g., `Edge_Junction1_Corridor2`).
   - `source_id`, `target_id`: Connected PlaceNode IDs.
   - `length_m`: Metric travel distance along passage.
   - `traversability`: Surface traversability score in $[0.0, 1.0]$.
   - `risk`: Obstacle proximity / hazard score in $[0.0, 1.0]$ (derived from ESDF clearance).
   - `uncertainty`: Localization uncertainty along edge.
   - `direction`: Enum `EdgeDirection` (`BIDIRECTIONAL`, `FORWARD`, `BACKWARD`).
   - `is_blocked`: Boolean flag indicating dynamic physical blockage (closed door, obstacle).
   - `last_validated_ts`: Timestamp of last transit observation.

3. **Multi-Criterion Edge Cost Function (Planlama-19 Section 9.4):**
   For routing, edge traversal cost is defined as:
   $$C(e) = \alpha \cdot d_e + \beta \cdot r_e + \gamma \cdot u_e + \delta \cdot s_e$$
   where $d_e$ is length, $r_e$ is risk, $u_e$ is uncertainty, and $s_e = 1.0 - \text{traversability}$. Blocked edges ($e.\text{is\_blocked} = \text{True}$) are excluded from open exploration or given infinite penalty.

4. **A* Routing with Admissible Heuristic (Planlama-19 Section 9.5):**
   - Evaluation function: $f(n) = g(n) + h(n)$.
   - Admissible Heuristic: $h(n) = \text{EuclideanDistance}(n, \text{goal}) \cdot \alpha$. Because Euclidean distance is the shortest physical path between any two points, it never overestimates true graph traversal distance, guaranteeing optimality.
   - Routing Policies: `SHORTEST` (minimizes physical distance), `SAFEST` (minimizes hazard and maximizes clearance), `BALANCED` (optimizes composite cost).

5. **Place Recognition and Merge Policy (Planlama-19 Section 9.2 & 9.3):**
   - Automatic junction inference from trajectory heading changes ($> 60^\circ$) and minimum spatial separation ($d \ge 1.5\text{ m}$).
   - Candidates are merged into existing nodes only when both metric Mahalanobis distance ($D_M \le 2.0$) and appearance descriptor cosine similarity ($S \ge 0.85$) hold.
   - If a runner-up candidate is within the ambiguity margin ($|S_1 - S_2| < \delta_{\text{margin}}$), candidates are maintained as separate hypotheses (`AMBIGUOUS_HOLD`) to prevent graph corruption in symmetric corridors.

6. **C++20 Zero-Heap Priority Queue Router:**
   - In `core_cpp/include/stv/spatial/topological_graph.hpp`, nodes and edges are indexed in contiguous vectors.
   - The inner priority queue operations and open/closed sets avoid dynamic allocations during graph traversals.

7. **Lossless Persistence Across Process Restarts:**
   - `TopologicalPlaceGraph` is serialized within `SpatialMapPackage` (`SpatialMapStore`).
   - Process restart or cold reload restores the full graph topology, allowing instant route queries back to `start` from any verified localized node.

## Consequences
- **Positive:** Scenario A (Labyrinth return) is solved deterministically; intermediate forward step memories can be purged without losing navigation capability.
- **Positive:** Blocked edges dynamically redirect routes via alternative cycles/loops.
- **Positive:** Zero-heap C++20 priority queue delivers sub-millisecond A* pathfinding on edge robotics devices.
- **Negative:** Topological graph depends on upstream odometry/pose graph quality for metric coordinates; poor odometry may distort Euclidean heuristics, mitigated by metric-free graph fallbacks.
