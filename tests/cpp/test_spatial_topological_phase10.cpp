#include "test_framework.hpp"
#include "stv/spatial/topological_graph.hpp"
#include <vector>

using namespace stv::spatial;

STV_TEST(SpatialTopologicalPhase10, TopologicalGraphStructureAndNodes) {
    TopologicalGraphCpp graph;

    uint32_t n1 = graph.add_node("Start", PlaceTypeCpp::START, 0.0, 0.0);
    uint32_t n2 = graph.add_node("Junction_1", PlaceTypeCpp::JUNCTION, 5.0, 0.0);
    uint32_t n3 = graph.add_node("DeadEnd_1", PlaceTypeCpp::DEAD_END, 5.0, 5.0);

    ASSERT_EQ(graph.node_count(), 3);
    ASSERT_TRUE(n1 != 0 && n2 != 0 && n3 != 0);

    uint32_t e1 = graph.add_edge(n1, n2, 5.0, 1.0, 0.0, 0.0, EdgeDirectionCpp::BIDIRECTIONAL);
    uint32_t e2 = graph.add_edge(n2, n3, 5.0, 0.9, 0.1, 0.0, EdgeDirectionCpp::BIDIRECTIONAL);

    ASSERT_EQ(graph.edge_count(), 2);
    ASSERT_TRUE(e1 != 0 && e2 != 0);

    const auto* node_ptr = graph.get_node(n1);
    ASSERT_TRUE(node_ptr != nullptr);
    ASSERT_EQ(node_ptr->label, "Start");
    ASSERT_TRUE(node_ptr->place_type == PlaceTypeCpp::START);

    const auto* edge_ptr = graph.get_edge(e1);
    ASSERT_TRUE(edge_ptr != nullptr);
    ASSERT_NEAR(edge_ptr->length_m, 5.0, 1e-5);
    ASSERT_FALSE(edge_ptr->is_blocked);
}

STV_TEST(SpatialTopologicalPhase10, AStarShortestPathAndHeuristic) {
    TopologicalGraphCpp graph;

    // Linear chain: 1 -> 2 -> 3 -> 4
    uint32_t n1 = graph.add_node("P1", PlaceTypeCpp::START, 0.0, 0.0);
    uint32_t n2 = graph.add_node("P2", PlaceTypeCpp::CORRIDOR, 2.0, 0.0);
    uint32_t n3 = graph.add_node("P3", PlaceTypeCpp::CORRIDOR, 4.0, 0.0);
    uint32_t n4 = graph.add_node("P4", PlaceTypeCpp::ROOM, 6.0, 0.0);

    graph.add_edge(n1, n2, 2.0, 1.0, 0.0, 0.0, EdgeDirectionCpp::BIDIRECTIONAL);
    graph.add_edge(n2, n3, 2.0, 1.0, 0.0, 0.0, EdgeDirectionCpp::BIDIRECTIONAL);
    graph.add_edge(n3, n4, 2.0, 1.0, 0.0, 0.0, EdgeDirectionCpp::BIDIRECTIONAL);

    RoutePlanCpp plan = graph.plan_route(n1, n4, RoutingPolicyCpp::SHORTEST);

    ASSERT_TRUE(plan.status == RouteStatusCpp::SUCCESS);
    ASSERT_EQ(plan.path_node_ids.size(), 4);
    ASSERT_EQ(plan.path_node_ids[0], n1);
    ASSERT_EQ(plan.path_node_ids[1], n2);
    ASSERT_EQ(plan.path_node_ids[2], n3);
    ASSERT_EQ(plan.path_node_ids[3], n4);
    ASSERT_NEAR(plan.total_length_m, 6.0, 1e-5);
    ASSERT_TRUE(plan.total_cost > 0.0);
}

STV_TEST(SpatialTopologicalPhase10, BlockedEdgeDynamicDetour) {
    TopologicalGraphCpp graph;

    /* Diamond loop:
     *      n2 (primary shortcut, len=2.0)
     *     /  \
     *   n1    n3 (goal)
     *     \  /
     *      n4 (detour loop, len=4.0)
     */

    uint32_t n1 = graph.add_node("Start", PlaceTypeCpp::START, 0.0, 0.0);
    uint32_t n2 = graph.add_node("Shortcut", PlaceTypeCpp::CORRIDOR, 2.0, 1.0);
    uint32_t n3 = graph.add_node("Goal", PlaceTypeCpp::ROOM, 4.0, 0.0);
    uint32_t n4 = graph.add_node("Detour", PlaceTypeCpp::CORRIDOR, 2.0, -2.0);

    uint32_t e12 = graph.add_edge(n1, n2, 2.23, 1.0, 0.0, 0.0, EdgeDirectionCpp::BIDIRECTIONAL);
    graph.add_edge(n2, n3, 2.23, 1.0, 0.0, 0.0, EdgeDirectionCpp::BIDIRECTIONAL);

    graph.add_edge(n1, n4, 2.83, 1.0, 0.0, 0.0, EdgeDirectionCpp::BIDIRECTIONAL);
    graph.add_edge(n4, n3, 2.83, 1.0, 0.0, 0.0, EdgeDirectionCpp::BIDIRECTIONAL);

    // Initial plan uses shortcut (n1 -> n2 -> n3)
    RoutePlanCpp plan1 = graph.plan_route(n1, n3, RoutingPolicyCpp::SHORTEST);
    ASSERT_TRUE(plan1.status == RouteStatusCpp::SUCCESS);
    ASSERT_EQ(plan1.path_node_ids.size(), 3);
    ASSERT_EQ(plan1.path_node_ids[1], n2);

    // Now mark shortcut edge blocked (e.g. closed fire door)
    graph.mark_edge_blocked(e12, true);

    // Plan again: router must dynamically take detour (n1 -> n4 -> n3)
    RoutePlanCpp plan2 = graph.plan_route(n1, n3, RoutingPolicyCpp::SHORTEST, true);
    ASSERT_TRUE(plan2.status == RouteStatusCpp::SUCCESS);
    ASSERT_EQ(plan2.path_node_ids.size(), 3);
    ASSERT_EQ(plan2.path_node_ids[0], n1);
    ASSERT_EQ(plan2.path_node_ids[1], n4);
    ASSERT_EQ(plan2.path_node_ids[2], n3);
    ASSERT_TRUE(plan2.blocked_edges_avoided >= 1);
}

STV_TEST(SpatialTopologicalPhase10, DeadEndDetectionAndIsolation) {
    TopologicalGraphCpp graph;

    uint32_t n1 = graph.add_node("Start", PlaceTypeCpp::START, 0.0, 0.0);
    uint32_t n2 = graph.add_node("Junction", PlaceTypeCpp::JUNCTION, 2.0, 0.0);
    uint32_t n_dead = graph.add_node("Trap", PlaceTypeCpp::DEAD_END, 2.0, 3.0);
    uint32_t n3 = graph.add_node("Exit", PlaceTypeCpp::ROOM, 4.0, 0.0);

    graph.add_edge(n1, n2, 2.0, 1.0, 0.0, 0.0, EdgeDirectionCpp::BIDIRECTIONAL);
    graph.add_edge(n2, n_dead, 3.0, 1.0, 0.0, 0.0, EdgeDirectionCpp::BIDIRECTIONAL);
    graph.add_edge(n2, n3, 2.0, 1.0, 0.0, 0.0, EdgeDirectionCpp::BIDIRECTIONAL);

    auto dead_ends = graph.find_dead_ends();
    bool found_trap = false;
    for (uint32_t id : dead_ends) {
        if (id == n_dead) found_trap = true;
    }
    ASSERT_TRUE(found_trap);

    // Routing from Start to Exit should never visit the dead-end
    RoutePlanCpp plan = graph.plan_route(n1, n3, RoutingPolicyCpp::SHORTEST);
    ASSERT_TRUE(plan.status == RouteStatusCpp::SUCCESS);
    for (uint32_t id : plan.path_node_ids) {
        ASSERT_TRUE(id != n_dead);
    }
}
