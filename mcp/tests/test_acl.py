"""Tests for MCP Multi-Tenant Access Control List (ACL) Isolation.
Conforms to Master Plan Section 6.3, Section 6.7 & Section 6.10.
"""

import pytest
from mcp.qdrant_store import QdrantStore
from mcp.schemas import STVEventPayload
from mcp.stv_adapter import STVAdapter


class TestTenantACL:
    @pytest.fixture
    def adapter(self):
        return STVAdapter()

    @pytest.fixture
    def store(self):
        return QdrantStore(use_in_memory=True)

    def test_stream_acl_denies_unauthorized_tenant(self, adapter):
        # team-b is only authorized for cam1 and conveyor-cam according to policies/data_access.yaml
        res = adapter.get_latest_result(stream_id="camera-front", tenant_id="team-b")
        assert res.success is False
        assert "AccessDenied" in res.error
        assert "team-b" in res.error

    def test_stream_acl_permits_authorized_tenant(self, adapter):
        # team-a is authorized for camera-front
        res = adapter.get_latest_result(stream_id="camera-front", tenant_id="team-a")
        assert res.success is True
        assert res.data["stream_id"] == "camera-front"

    def test_qdrant_multi_tenant_vector_isolation(self, store):
        # Create identical vector for team-a and team-b
        shared_vector = [0.1] * 768

        event_a = STVEventPayload(
            tenant_id="team-a",
            session_id="sess-A",
            event_type="object_seen",
            entity_id="entity_A1",
            timestamp_ns=1000,
            model_version="1.0.0",
            summary_text="Team A confidential robotic arm",
        )
        event_b = STVEventPayload(
            tenant_id="team-b",
            session_id="sess-B",
            event_type="object_seen",
            entity_id="entity_B1",
            timestamp_ns=2000,
            model_version="1.0.0",
            summary_text="Team B confidential conveyor box",
        )

        store.upsert_event(payload=event_a, vector=shared_vector, point_id="pt-a")
        store.upsert_event(payload=event_b, vector=shared_vector, point_id="pt-b")

        # Query as team-a
        results_a = store.search_events(query_vector=shared_vector, tenant_id="team-a", limit=10)
        assert len(results_a) == 1
        assert results_a[0]["id"] == "pt-a"
        assert results_a[0]["payload"]["tenant_id"] == "team-a"

        # Query as team-b
        results_b = store.search_events(query_vector=shared_vector, tenant_id="team-b", limit=10)
        assert len(results_b) == 1
        assert results_b[0]["id"] == "pt-b"
        assert results_b[0]["payload"]["tenant_id"] == "team-b"

        # Query as non-existent tenant
        results_c = store.search_events(query_vector=shared_vector, tenant_id="team-unknown", limit=10)
        assert len(results_c) == 0
