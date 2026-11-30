# ADR-0012: Semantic 3D Scene Graph, Frame-Aware Spatial Relations, and Entity Movement History

## Status
Accepted

## Context
Under Planlama-19 Section 10 (Semantik sahne grafiği ve uzamsal ilişkiler), Section 24 (Faz 11: Semantik scene graph), Section 9.7 (İnsan harita analojisi ve oda etiketleri), and `SPAT-CAP-08`, SpaceTeknopoliVision requires a unified, heterogeneous semantic 3D scene graph layer connecting rooms, places, surfaces, entities, states, events, and coordinate revisions.

Specific engineering and geometric challenges addressed:
1. **Ambiguity of Directional Relations Without Explicit Reference Frames (Section 10.1 & 10.2):**
   - The statement "Object A is to the left of Object B" is mathematically ill-posed without declaring the reference observer orientation.
   - For example, if an observer looks at a table from the south, an object on the western side is to the left. If the observer walks around the table to the north (a $180^\circ$ yaw rotation), that exact same object is now to the right.
   - Directional relations (`LEFT_OF`, `RIGHT_OF`, `IN_FRONT_OF`, `BEHIND`, `ABOVE`, `BELOW`) MUST explicitly state their reference coordinate frame (`CAMERA`, `WORLD`, `OBJECT_CENTRIC`, `USER_CENTRIC`).
2. **Physical Planar Support vs Floating Objects (Section 10.2):**
   - Bounding-box collision or overlap alone is insufficient to assert that Object A is on top of Surface B.
   - A physical support relation (`SUPPORTS`, `ON_TOP_OF`) requires:
     a) Surface normal aligned with gravity/up vector ($\mathbf{n} \cdot \mathbf{u}_{\text{up}} \ge \cos 15^\circ$);
     b) Horizontal 2D footprint overlap ($\text{IoU}_{2D} \ge 0.10$ or center containment);
     c) Physical contact gap within metric tolerance ($0 \le \Delta z \le z_{\text{thresh}}$, e.g., $5\text{ cm}$).
     Floating objects or non-upward surfaces must never form support edges.
3. **Probabilistic Room Hypotheses vs Confirmed User Labels (Section 9.7 & 10.1):**
   - Autonomous vision models produce probabilistic room suggestions with confidence (e.g. `{"kitchen": 0.85, "corridor": 0.15}`).
   - When a human user labels or corrects a room (e.g. "Room 4 is the Dining Room"), this label must not erase the underlying typed node ID (`room_id`) or alter the graph topology. Semantic labels and hypotheses must be kept in distinct, dedicated schema fields.
4. **Entity Relocation and Temporal Movement Events (Section 10.4):**
   - When an entity moves in the world (e.g., a mug is relocated from the dining table to an office desk), its identity (`entity_id`) remains strictly immutable.
   - Obsolete physical relations (`ON_TOP_OF(mug, dining_table)`) are deactivated/archived with an expiration timestamp.
   - New physical relations (`ON_TOP_OF(mug, office_desk)`) are activated, and a temporal `EntityMovementEvent` node is inserted with `MOVED_FROM` and `MOVED_TO` directed edges to preserve full episodic provenance.

## Decision

We implement the Semantic 3D Scene Graph layer across C++20 and Python with zero-heap geometric relation operators and lossless map package persistence:

1. **Heterogeneous Graph Schema (`NodeType` & `EdgeType`):**
   - **Node Types:**
     - `PLACE`: Topological place reference node.
     - `ROOM`: Semantic spatial volume/room.
     - `PASSAGE`: Physical doorway or transition zone.
     - `SURFACE`: Planar surface (tabletop, counter, floor, shelf) with normal and 2D bounds.
     - `ENTITY`: Detected physical 3D object instance with immutable `entity_id`.
     - `STATE`: Discrete entity state (e.g., screen on/off, drawer open/closed).
     - `EVENT`: Temporal occurrence (e.g. `EntityMovementEvent`).
     - `LANDMARK`: Distinctive visual/geometric anchor.
     - `MAP_REVISION`: Coordinate revision marker.
   - **Edge Types:**
     - Structural/Containment: `CONTAINS`, `INSIDE`, `ADJACENT_TO`, `OBSERVED_AT`, `PART_OF`.
     - Physical/Contact: `SUPPORTS`, `ON_TOP_OF`, `NEAR`, `TOUCHING`.
     - Frame-Aware Directional: `LEFT_OF`, `RIGHT_OF`, `IN_FRONT_OF`, `BEHIND`, `ABOVE`, `BELOW`.
     - Temporal/Episodic: `MOVED_FROM`, `MOVED_TO`, `STATE_TRANSITION`, `SAME_ENTITY_HYPOTHESIS`.

2. **Frame-Aware Directional Relation Formula (Section 10.2):**
   Given two 3D positions $\mathbf{p}_A, \mathbf{p}_B \in \mathbb{R}^3$, the relative offset is $\Delta \mathbf{p} = \mathbf{p}_A - \mathbf{p}_B$.
   For a declared reference frame with orthonormal right vector $\mathbf{r}_{\text{frame}}$ and forward vector $\mathbf{f}_{\text{frame}}$:
   - Lateral projection: $s_x = \Delta \mathbf{p}^T \mathbf{r}_{\text{frame}}$
   - Longitudinal projection: $s_y = \Delta \mathbf{p}^T \mathbf{f}_{\text{frame}}$
   - If $s_x < -\delta_{\text{lateral}}$, Object A is `LEFT_OF` Object B in that frame.
   - If $s_x > +\delta_{\text{lateral}}$, Object A is `RIGHT_OF` Object B in that frame.
   - If $s_y > +\delta_{\text{long}}$, Object A is `IN_FRONT_OF` Object B in that frame.
   - If $s_y < -\delta_{\text{long}}$, Object A is `BEHIND` Object B in that frame.
   - Rotating the frame by $180^\circ$ around the vertical axis negates $\mathbf{r}_{\text{frame}}$ and $\mathbf{f}_{\text{frame}}$, strictly inverting `LEFT_OF` to `RIGHT_OF` and `IN_FRONT_OF` to `BEHIND`.

3. **Physical Support and Containment Engine:**
   - Evaluates planar distance $d = |\mathbf{n}^T \mathbf{p}_{\text{bottom}} + d_{\text{plane}}|$.
   - Validates horizontal 2D bounding box intersection against surface boundaries.
   - Enforces gravity alignment $\mathbf{n} \cdot \mathbf{u}_{\text{up}} \ge \cos 15^\circ$.
   - Floating objects ($d > z_{\text{thresh}}$) are rejected with no support edge emitted.

4. **Room Classification & User Confirmation Separation:**
   - `RoomHypothesis` contains model-suggested distribution (probabilities, top class, model confidence).
   - `ConfirmedUserLabel` contains human override text, user ID, and confirmation timestamp.
   - The underlying `room_id` and graph topology are strictly unaffected by user renames.

5. **Entity Relocation History & Temporal Edges:**
   - `record_entity_movement(entity_id, new_pose, new_surface_id)` marks prior spatial relations as inactive with expiration timestamp, instantiates an `EntityMovementEvent`, and attaches `MOVED_FROM` and `MOVED_TO` edges.
   - The entity's primary `entity_id` is never changed or reallocated.

6. **C++20 Zero-Heap Geometry Engine:**
   - Implemented in `core_cpp/include/stv/spatial/scene_graph.hpp` and `core_cpp/src/spatial/scene_graph.cpp`.
   - Uses value-typed structures (`BoundingBox3D`, `SupportSurface`, `DirectionalFrame`, `SpatialRelationResult`).
   - Zero heap allocation during per-frame relation evaluations.

7. **Lossless Map Persistence & CLI Tools:**
   - Integrated into `SpatialMapPackage` (`map_store.py`) with atomic serialize/deserialize.
   - Exposed through `stv session slam map query-relations` and `stv session slam map inspect-scene`.
