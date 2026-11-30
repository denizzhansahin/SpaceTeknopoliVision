#include "test_framework.hpp"
#include "stv/spatial/scene_graph.hpp"
#include <cmath>

using namespace stv::spatial;

STV_TEST(SpatialSceneGraphPhase11, DirectionalRelationFrameAwareAnd180Inversion) {
    // Object A (e.g. Phone) and Object B (e.g. Cup)
    BoundingBox3DCpp bbox_a;
    bbox_a.center = {-0.3, 2.0, 0.8};
    bbox_a.extents = {0.15, 0.08, 0.02};

    BoundingBox3DCpp bbox_b;
    bbox_b.center = {0.3, 2.0, 0.8};
    bbox_b.extents = {0.10, 0.10, 0.12};

    // Frame 1: Observer at origin looking forward (+Y). Right is (+X).
    DirectionalFrameCpp frame_north;
    frame_north.frame_type = ReferenceFrameCpp::CAMERA;
    frame_north.origin = {0.0, 0.0, 0.8};
    frame_north.forward = {0.0, 1.0, 0.0};
    frame_north.right = {1.0, 0.0, 0.0};
    frame_north.up = {0.0, 0.0, 1.0};

    auto res1 = compute_directional_relation(bbox_a, bbox_b, frame_north);
    ASSERT_TRUE(res1.lateral == DirectionalRelationTypeCpp::LEFT_OF);
    ASSERT_TRUE(res1.lateral_proj < -0.1);

    // Frame 2: Observer rotated 180 degrees (looking -Y from behind the table). Right is (-X).
    DirectionalFrameCpp frame_south;
    frame_south.frame_type = ReferenceFrameCpp::CAMERA;
    frame_south.origin = {0.0, 4.0, 0.8};
    frame_south.forward = {0.0, -1.0, 0.0};
    frame_south.right = {-1.0, 0.0, 0.0};
    frame_south.up = {0.0, 0.0, 1.0};

    auto res2 = compute_directional_relation(bbox_a, bbox_b, frame_south);
    ASSERT_TRUE(res2.lateral == DirectionalRelationTypeCpp::RIGHT_OF);
    ASSERT_TRUE(res2.lateral_proj > 0.1);

    // Verify exact mathematical inversion: s_x(north) == -s_x(south)
    ASSERT_NEAR(res1.lateral_proj, -res2.lateral_proj, 1e-6);
}

STV_TEST(SpatialSceneGraphPhase11, PlanarSupportAndFloatingRejection) {
    // Table surface at z = 0.75m
    SupportSurfaceCpp table;
    table.center = {0.0, 1.5, 0.75};
    table.extent_x = 1.2;
    table.extent_y = 0.8;
    table.normal = {0.0, 0.0, 1.0};

    // 1. Mug resting on table: center z = 0.80, height = 0.10 -> bottom z = 0.75, gap = 0.0
    BoundingBox3DCpp mug_on_table;
    mug_on_table.center = {0.1, 1.5, 0.80};
    mug_on_table.extents = {0.10, 0.10, 0.10};

    auto sup1 = evaluate_support_relation(mug_on_table, table);
    ASSERT_TRUE(sup1.supported);
    ASSERT_NEAR(sup1.vertical_gap, 0.0, 1e-5);
    ASSERT_TRUE(sup1.confidence > 0.8);

    // 2. Floating mug: center z = 1.00 -> bottom z = 0.95 -> gap = 0.20m (> 5cm threshold)
    BoundingBox3DCpp floating_mug;
    floating_mug.center = {0.1, 1.5, 1.00};
    floating_mug.extents = {0.10, 0.10, 0.10};

    auto sup2 = evaluate_support_relation(floating_mug, table);
    ASSERT_FALSE(sup2.supported);

    // 3. Mug completely outside table bounds horizontally
    BoundingBox3DCpp mug_outside;
    mug_outside.center = {2.0, 1.5, 0.80};
    mug_outside.extents = {0.10, 0.10, 0.10};

    auto sup3 = evaluate_support_relation(mug_outside, table);
    ASSERT_FALSE(sup3.supported);

    // 4. Heavily tilted surface (e.g. 35 degrees > 15 degrees limit)
    SupportSurfaceCpp tilted_surf;
    tilted_surf.center = {0.0, 1.5, 0.75};
    tilted_surf.extent_x = 1.2;
    tilted_surf.extent_y = 0.8;
    tilted_surf.normal = {0.573, 0.0, 0.819}; // ~35 deg tilt

    auto sup4 = evaluate_support_relation(mug_on_table, tilted_surf);
    ASSERT_FALSE(sup4.supported);
}

STV_TEST(SpatialSceneGraphPhase11, Containment2DPolygon) {
    std::vector<std::pair<double, double>> room_poly = {
        {0.0, 0.0},
        {4.0, 0.0},
        {4.0, 5.0},
        {0.0, 5.0}
    };

    auto c1 = evaluate_containment_2d(2.0, 2.5, room_poly);
    ASSERT_TRUE(c1.contained);

    auto c2 = evaluate_containment_2d(5.5, 2.5, room_poly);
    ASSERT_FALSE(c2.contained);
}

STV_TEST(SpatialSceneGraphPhase11, ProximityEvaluation) {
    BoundingBox3DCpp a;
    a.center = {0.0, 0.0, 0.0};
    a.extents = {0.2, 0.2, 0.2};

    BoundingBox3DCpp b_near;
    b_near.center = {0.4, 0.3, 0.0}; // dist = 0.5m
    b_near.extents = {0.2, 0.2, 0.2};

    BoundingBox3DCpp c_far;
    c_far.center = {2.0, 1.5, 0.0}; // dist = 2.5m
    c_far.extents = {0.2, 0.2, 0.2};

    auto p1 = evaluate_proximity(a, b_near, 1.0);
    ASSERT_TRUE(p1.near);
    ASSERT_NEAR(p1.distance, 0.5, 1e-4);

    auto p2 = evaluate_proximity(a, c_far, 1.0);
    ASSERT_FALSE(p2.near);
    ASSERT_NEAR(p2.distance, 2.5, 1e-4);
}

STV_TEST(SpatialSceneGraphPhase11, SceneGraphCppContainerAndEdges) {
    SceneGraphCpp sg;

    SceneNodeCpp room;
    room.node_id = 1;
    room.node_type = NodeTypeCpp::ROOM;
    room.label = "Living_Room";
    room.room_id = "room_01";
    sg.add_node(room);

    SceneNodeCpp table;
    table.node_id = 2;
    table.node_type = NodeTypeCpp::SURFACE;
    table.label = "Dining_Table";
    table.room_id = "room_01";
    sg.add_node(table);

    SceneNodeCpp mug;
    mug.node_id = 3;
    mug.node_type = NodeTypeCpp::ENTITY;
    mug.label = "Ceramic_Mug";
    mug.entity_id = "entity_042";
    mug.room_id = "room_01";
    sg.add_node(mug);

    ASSERT_EQ(sg.node_count(), 3);

    // Edges
    SceneEdgeCpp e1;
    e1.edge_id = 1;
    e1.source_id = 1; // Room
    e1.target_id = 2; // Table
    e1.edge_type = EdgeTypeCpp::CONTAINS;
    sg.add_edge(e1);

    SceneEdgeCpp e2;
    e2.edge_id = 2;
    e2.source_id = 2; // Table
    e2.target_id = 3; // Mug
    e2.edge_type = EdgeTypeCpp::SUPPORTS;
    sg.add_edge(e2);

    ASSERT_EQ(sg.edge_count(), 2);

    auto sup_edges = sg.find_edges_by_type(EdgeTypeCpp::SUPPORTS);
    ASSERT_EQ(sup_edges.size(), 1);
    ASSERT_EQ(sup_edges[0]->target_id, 3);

    // Deactivate edge
    bool deact = sg.deactivate_edge(2);
    ASSERT_TRUE(deact);

    auto active_sup = sg.find_edges_by_type(EdgeTypeCpp::SUPPORTS, true);
    ASSERT_EQ(active_sup.size(), 0);

    auto all_sup = sg.find_edges_by_type(EdgeTypeCpp::SUPPORTS, false);
    ASSERT_EQ(all_sup.size(), 1);
    ASSERT_FALSE(all_sup[0]->active);
}
