"""Tests for STV MCP Read-Only Tools and JSON-RPC Protocol.
Conforms to Master Plan Section 6.4, Section 6.8 & Section 6.11 (Gate 5).
"""

import json
import pytest
from mcp.server import MCPServerCore
from mcp.stv_adapter import STVAdapter


class TestReadOnlyTools:
    @pytest.fixture
    def core(self):
        return MCPServerCore()

    @pytest.fixture
    def adapter(self):
        return STVAdapter()

    def test_jsonrpc_initialize_and_ping(self, core):
        init_req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        }
        res = core.dispatch_jsonrpc(init_req)
        assert res["jsonrpc"] == "2.0"
        assert res["id"] == 1
        assert "serverInfo" in res["result"]
        assert res["result"]["serverInfo"]["name"] == "SpaceTeknopoliVision Read-Only Vision Bridge"

        ping_req = {"jsonrpc": "2.0", "id": 2, "method": "ping"}
        ping_res = core.dispatch_jsonrpc(ping_req)
        assert ping_res["result"] == {}

    def test_all_nine_tools_registered(self, core):
        list_req = {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}
        res = core.dispatch_jsonrpc(list_req)
        tools = res["result"]["tools"]
        assert len(tools) == 9

        tool_names = {t["name"] for t in tools}
        expected = {
            "stv.get_health",
            "stv.list_streams",
            "stv.get_latest_result",
            "stv.search_entities",
            "stv.get_entity_history",
            "stv.get_map",
            "stv.get_events",
            "stv.get_artifact",
            "stv.propose_task",
        }
        assert tool_names == expected

    def test_stv_get_health(self, adapter):
        res = adapter.get_health()
        assert res.success is True
        assert res.data["status"] == "healthy"
        assert res.data["read_only"] is True
        assert "device_backend" in res.data
        assert "robotics_status" in res.data

    def test_stv_list_streams_no_raw_images(self, adapter):
        res = adapter.list_streams(tenant_id="default-tenant")
        assert res.success is True
        streams = res.data["streams"]
        assert len(streams) >= 1
        for s in streams:
            assert "raw_frame" not in s
            assert "fps" in s
            assert "resolution" in s
            assert "has_depth" in s
            assert s["is_metric_depth"] is False  # Honest unscaled relative (§8.2)

    def test_stv_get_latest_result_structure(self, adapter):
        res = adapter.get_latest_result("camera-front", tenant_id="default-tenant")
        assert res.success is True
        data = res.data
        assert data["stream_id"] == "camera-front"
        assert len(data["detections"]) >= 1
        assert "robotics" in data
        assert data["robotics"]["status"] == "AVAILABLE"
        assert data["robotics"]["metric_scale_status"] == "UNSCALED_RELATIVE"
        assert "raw_frame" not in data

    def test_stv_propose_task_strictly_advisory_no_actuator(self, adapter):
        res = adapter.propose_task(
            title="Inspect cargo box",
            target_entity_id="entity_002",
            parameters={"inspect_mode": "visual"},
        )
        assert res.success is True
        data = res.data
        assert data["target_entity_id"] == "entity_002"
        # Invariant: actuator execution strictly False
        assert data["actuator_direct_command"] is False
        assert data["safety_confirmation_required"] is True
        assert data["status"] == "PROPOSAL_PENDING_OPERATOR_APPROVAL"

    def test_stv_get_map_no_inline_point_cloud(self, adapter):
        res = adapter.get_map("map-001", tenant_id="default-tenant")
        assert res.success is True
        data = res.data
        assert data["inline_point_cloud"] is None
        assert "export_artifact_uri" in data
        assert data["export_artifact_uri"].startswith("stv://")

    def test_prompts_and_resources_dispatch(self, core):
        # Prompts list & get
        p_list = core.dispatch_jsonrpc({"jsonrpc": "2.0", "id": 10, "method": "prompts/list"})
        assert len(p_list["result"]["prompts"]) >= 3

        p_get = core.dispatch_jsonrpc({"jsonrpc": "2.0", "id": 11, "method": "prompts/get", "params": {"name": "system"}})
        assert "messages" in p_get["result"]
        assert "Never invent a detection" in p_get["result"]["messages"][0]["content"]["text"]

        # Resources list & read
        r_list = core.dispatch_jsonrpc({"jsonrpc": "2.0", "id": 12, "method": "resources/list"})
        assert len(r_list["result"]["resources"]) >= 2
