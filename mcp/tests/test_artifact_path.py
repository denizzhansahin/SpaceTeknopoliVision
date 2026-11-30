"""Tests for Artifact Path Traversal Defense and Scheme Whitelisting.
Conforms to Master Plan Section 6.10.
"""

import pytest
from mcp.stv_adapter import STVAdapter


class TestArtifactPathDefense:
    @pytest.fixture
    def adapter(self):
        return STVAdapter()

    def test_forbidden_schemes_are_rejected(self, adapter):
        forbidden_uris = [
            "file:///etc/passwd",
            "http://evil.com/payload.sh",
            "https://malicious.org/script.py",
            "ftp://files.org/data",
            "/absolute/local/path",
            "relative/path/without/scheme",
        ]

        for uri in forbidden_uris:
            res = adapter.get_artifact(uri)
            assert res.success is False
            assert "ForbiddenScheme" in res.error or "InvalidArtifactURI" in res.error

    def test_path_traversal_attempts_are_blocked(self, adapter):
        traversal_uris = [
            "stv://../../etc/passwd",
            "stv://artifacts/../../../secret.txt",
            "stv://artifacts/..%2f..%2fshadow",
            "stv://..\\..\\windows\\system32",
        ]

        for uri in traversal_uris:
            res = adapter.get_artifact(uri)
            assert res.success is False
            assert "PathTraversalDetected" in res.error

    def test_valid_stv_uri_resolves_cleanly(self, adapter):
        valid_uri = "stv://artifacts/benchmark_baseline.json"
        res = adapter.get_artifact(valid_uri)
        assert res.success is True
        assert res.data["uri"] == valid_uri
        assert "resolved_path" in res.data
        assert res.data["status"] in ("ACCESSIBLE", "NOT_FOUND")
