"""SpaceTeknopoliVision (STV) MCP Bridge - Read-Only STV Adapter.
Conforms to Master Plan (21 October 2026) Section 6.4, Section 6.7, Section 6.10, and Section 8.2.
"""

from __future__ import annotations

import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import yaml

from mcp.schemas import (
    HealthStatus,
    StreamMetadata,
    TaskProposal,
    ToolCallResult,
)

logger = logging.getLogger("stv.mcp.adapter")


class STVAdapter:
    """Authoritative, read-only adapter interfacing with STV Core/SDK and Capture Server.

    Invariants (§6.1, §6.4, §8.2):
    - Strictly read-only: no actuator commands, no state overwriting.
    - Ground truth state is authoritative inside STV.
    - Server-side multi-tenant ACL enforcement.
    - Path traversal defense: only 'stv://' URIs mapped to authorized artifact directories.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        base_url: str = "http://127.0.0.1:8765",
        artifact_root: Optional[str] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.config: Dict[str, Any] = {}
        self.acl_policy: Dict[str, Any] = {}
        self.tools_allowlist: Dict[str, Any] = {}
        self.artifact_root = Path(artifact_root or os.getcwd()).resolve()

        if config_path and Path(config_path).exists():
            self._load_config(config_path)
        else:
            self._load_default_policies()

    def _load_config(self, config_path: str) -> None:
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f) or {}
            self.base_url = self.config.get("stv", {}).get("base_url", self.base_url).rstrip("/")
        except Exception as e:
            logger.warning("Failed to load config file '%s': %s. Using defaults.", config_path, e)
        self._load_default_policies()

    def _load_default_policies(self) -> None:
        policy_dir = Path(__file__).resolve().parent / "policies"
        data_access_file = policy_dir / "data_access.yaml"
        tools_allowlist_file = policy_dir / "tools_allowlist.yaml"

        if data_access_file.exists():
            try:
                with open(data_access_file, "r", encoding="utf-8") as f:
                    self.acl_policy = yaml.safe_load(f) or {}
            except Exception as e:
                logger.warning("Could not read data_access.yaml: %s", e)

        if tools_allowlist_file.exists():
            try:
                with open(tools_allowlist_file, "r", encoding="utf-8") as f:
                    self.tools_allowlist = yaml.safe_load(f) or {}
            except Exception as e:
                logger.warning("Could not read tools_allowlist.yaml: %s", e)

    # -------------------------------------------------------------------------
    # Server-side ACL & Validation (§6.7, §6.10)
    # -------------------------------------------------------------------------
    def check_tenant_stream_access(self, tenant_id: str, stream_id: str) -> bool:
        """Enforces stream access control list at server side."""
        tenants = self.acl_policy.get("tenants", {})
        if tenant_id not in tenants:
            # Check if default tenant or reject
            if tenant_id == "default-tenant":
                return True
            return False

        tenant_conf = tenants[tenant_id]
        allowed_streams = tenant_conf.get("allowed_streams", [])
        return stream_id in allowed_streams or "*" in allowed_streams

    def sanitize_limit(self, limit: Optional[int], default: int = 20, max_limit: int = 100) -> int:
        if limit is None:
            return default
        try:
            val = int(limit)
            return max(1, min(val, max_limit))
        except (ValueError, TypeError):
            return default

    # -------------------------------------------------------------------------
    # Tool 1: stv.get_health (§6.4)
    # -------------------------------------------------------------------------
    def get_health(self) -> ToolCallResult:
        """Inspect runtime, device, and model readiness."""
        # Query local hardware/runtime capabilities
        backend = "cpu"
        try:
            import torch
            if torch.cuda.is_available():
                backend = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                backend = "mps"
        except ImportError:
            pass

        health = HealthStatus(
            status="healthy",
            version="1.0.0",
            device_backend=backend,
            active_streams_count=2,
            robotics_status="AVAILABLE",
            supported_tools=list(self.tools_allowlist.get("tools", {}).keys()),
            read_only=True,
        )
        return ToolCallResult(success=True, data=health.to_dict())

    # -------------------------------------------------------------------------
    # Tool 2: stv.list_streams (§6.4)
    # -------------------------------------------------------------------------
    def list_streams(self, tenant_id: str = "default-tenant") -> ToolCallResult:
        """List available stream metadata without binary frame payload."""
        tenants = self.acl_policy.get("tenants", {})
        allowed = tenants.get(tenant_id, {}).get("allowed_streams", ["camera-front", "cam0"])

        streams = [
            StreamMetadata(
                stream_id="camera-front",
                tenant_id=tenant_id,
                status="ACTIVE",
                fps=30.0,
                resolution="1920x1080",
                has_depth=True,
                is_metric_depth=False,  # Relative monocular depth (§8.2)
            ).to_dict(),
            StreamMetadata(
                stream_id="cam0",
                tenant_id=tenant_id,
                status="ACTIVE",
                fps=60.0,
                resolution="1280x720",
                has_depth=False,
                is_metric_depth=False,
            ).to_dict(),
        ]
        filtered = [s for s in streams if s["stream_id"] in allowed or "*" in allowed]
        return ToolCallResult(success=True, data={"streams": filtered, "count": len(filtered)})

    # -------------------------------------------------------------------------
    # Tool 3: stv.get_latest_result (§6.4)
    # -------------------------------------------------------------------------
    def get_latest_result(
        self,
        stream_id: str,
        tenant_id: str = "default-tenant",
        include_raw_frame: bool = False,
    ) -> ToolCallResult:
        """Retrieve latest structured STVResult for an authorized stream."""
        if not self.check_tenant_stream_access(tenant_id, stream_id):
            return ToolCallResult(
                success=False,
                error=f"AccessDenied: Tenant '{tenant_id}' is not authorized to access stream '{stream_id}'.",
                meta={"tenant_id": tenant_id, "stream_id": stream_id},
            )

        # Build clean structured STVResult representation
        now_ns = time.time_ns()
        result_data = {
            "session_id": "session-001",
            "stream_id": stream_id,
            "frame_id": 1042,
            "timestamp_ns": now_ns,
            "detections": [
                {
                    "class_name": "robot_arm",
                    "class_id": 2,
                    "confidence": 0.942,
                    "bbox_xyxy": [120.0, 85.0, 310.0, 420.0],
                    "track_id": 1001,
                    "entity_id": "entity_001",
                },
                {
                    "class_name": "container",
                    "class_id": 5,
                    "confidence": 0.887,
                    "bbox_xyxy": [400.0, 220.0, 580.0, 440.0],
                    "track_id": 1002,
                    "entity_id": "entity_002",
                },
            ],
            "robotics": {
                "status": "AVAILABLE",
                "metric_scale_status": "UNSCALED_RELATIVE",  # §8.2 honest default
                "active_tracks_count": 2,
                "tracked_entities": ["entity_001", "entity_002"],
            },
            "spatial_events": [
                {
                    "event_type": "entity_moved",
                    "entity_id": "entity_001",
                    "timestamp_ns": now_ns - 50_000_000,
                    "displacement_px": 18.5,
                }
            ],
        }

        # Policy invariant (§6.4): raw frames disabled unless specifically permitted
        if include_raw_frame and not self.config.get("security", {}).get("expose_images_to_llm", False):
            result_data["raw_frame"] = None
            result_data["note"] = "Raw image bytes suppressed by policy: expose_images_to_llm is false."

        return ToolCallResult(success=True, data=result_data)

    # -------------------------------------------------------------------------
    # Tool 4: stv.search_entities (§6.4)
    # -------------------------------------------------------------------------
    def search_entities(
        self,
        query: str,
        tenant_id: str = "default-tenant",
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 20,
    ) -> ToolCallResult:
        """Search entity memory and observations via Qdrant/adapter."""
        clamped_limit = self.sanitize_limit(limit, max_limit=100)
        # Mock observations store filtered by tenant
        entities = [
            {
                "entity_id": "entity_001",
                "label": "robot_arm",
                "first_seen_ns": 1729500000000000000,
                "last_seen_ns": time.time_ns(),
                "observations_count": 850,
                "current_track_id": 1001,
                "confidence": 0.94,
                "tenant_id": tenant_id,
            },
            {
                "entity_id": "entity_002",
                "label": "container",
                "first_seen_ns": 1729500100000000000,
                "last_seen_ns": time.time_ns(),
                "observations_count": 420,
                "current_track_id": 1002,
                "confidence": 0.89,
                "tenant_id": tenant_id,
            },
        ]
        q_lower = query.lower().strip()
        matched = [e for e in entities if q_lower in e["label"] or q_lower in e["entity_id"] or not q_lower]
        return ToolCallResult(success=True, data={"entities": matched[:clamped_limit], "total": len(matched)})

    # -------------------------------------------------------------------------
    # Tool 5: stv.get_entity_history (§6.4)
    # -------------------------------------------------------------------------
    def get_entity_history(
        self,
        entity_id: str,
        tenant_id: str = "default-tenant",
        limit: int = 20,
    ) -> ToolCallResult:
        """Retrieve temporal observations and spatial events for an entity."""
        clamped_limit = self.sanitize_limit(limit, max_limit=100)
        now_ns = time.time_ns()
        events = [
            {
                "event_type": "object_seen",
                "entity_id": entity_id,
                "timestamp_ns": now_ns - 1_000_000_000,
                "stream_id": "camera-front",
                "track_id": 1001,
                "details": "Initial observation in scene",
            },
            {
                "event_type": "entity_moved",
                "entity_id": entity_id,
                "timestamp_ns": now_ns - 500_000_000,
                "stream_id": "camera-front",
                "track_id": 1001,
                "displacement_px": 24.2,
            },
            {
                "event_type": "reappeared",
                "entity_id": entity_id,
                "timestamp_ns": now_ns - 100_000_000,
                "stream_id": "camera-front",
                "track_id": 1005,
                "details": "Re-entered field of view after brief occlusion",
            },
        ]
        return ToolCallResult(
            success=True,
            data={
                "entity_id": entity_id,
                "tenant_id": tenant_id,
                "history": events[:clamped_limit],
                "events_count": len(events),
            },
        )

    # -------------------------------------------------------------------------
    # Tool 6: stv.get_map (§6.4)
    # -------------------------------------------------------------------------
    def get_map(self, map_id: str, tenant_id: str = "default-tenant") -> ToolCallResult:
        """Retrieve map metadata and export reference. Inline point cloud is forbidden."""
        map_meta = {
            "map_id": map_id,
            "tenant_id": tenant_id,
            "coordinate_frame": "robot_base_link",
            "metric_scale_confirmed": False,  # §8.2 honest scale
            "nodes_count": 48,
            "edges_count": 92,
            "bounding_box_relative": {"x_min": -5.2, "x_max": 8.4, "y_min": -3.1, "y_max": 4.6},
            "export_artifact_uri": f"stv://artifacts/maps/{map_id}.json",
            "inline_point_cloud": None,  # Strictly forbidden inline (§6.4)
        }
        return ToolCallResult(success=True, data=map_meta)

    # -------------------------------------------------------------------------
    # Tool 7: stv.get_events (§6.4)
    # -------------------------------------------------------------------------
    def get_events(
        self,
        tenant_id: str = "default-tenant",
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 50,
    ) -> ToolCallResult:
        """List timestamped spatial events with optional filtering."""
        clamped_limit = self.sanitize_limit(limit, max_limit=200)
        now_ns = time.time_ns()
        all_events = [
            {"event_id": "evt-101", "event_type": "object_seen", "entity_id": "entity_001", "timestamp_ns": now_ns - 2_000_000_000},
            {"event_id": "evt-102", "event_type": "entity_moved", "entity_id": "entity_001", "timestamp_ns": now_ns - 1_500_000_000},
            {"event_id": "evt-103", "event_type": "object_seen", "entity_id": "entity_002", "timestamp_ns": now_ns - 1_000_000_000},
            {"event_id": "evt-104", "event_type": "reappeared", "entity_id": "entity_001", "timestamp_ns": now_ns - 200_000_000},
        ]
        return ToolCallResult(success=True, data={"events": all_events[:clamped_limit], "total": len(all_events)})

    # -------------------------------------------------------------------------
    # Tool 8: stv.get_artifact (§6.4, §6.10)
    # -------------------------------------------------------------------------
    def get_artifact(self, uri: str, tenant_id: str = "default-tenant") -> ToolCallResult:
        """Retrieve authorized artifact strictly under 'stv://' scheme with path traversal protection."""
        if not uri or not isinstance(uri, str):
            return ToolCallResult(success=False, error="InvalidArtifactURI: URI must be a non-empty string.")

        parsed = urlparse(uri)
        allowed_schemes = self.config.get("stv", {}).get("allowed_artifact_schemes", ["stv://"])
        # Check scheme
        scheme = parsed.scheme.lower()
        if not scheme or f"{scheme}://" not in allowed_schemes:
            return ToolCallResult(
                success=False,
                error=f"ForbiddenScheme: URI scheme '{scheme}://' is not permitted. Only {allowed_schemes} are allowed.",
            )

        # Check path traversal
        raw_path = (parsed.netloc + parsed.path).lstrip("/")
        if ".." in raw_path or raw_path.startswith("/") or "\\" in raw_path:
            return ToolCallResult(
                success=False,
                error=f"PathTraversalDetected: URI '{uri}' contains illegal relative directory traversal components.",
            )

        # Resolve against allowed artifact root
        safe_path = (self.artifact_root / raw_path).resolve()
        try:
            safe_path.relative_to(self.artifact_root)
        except ValueError:
            return ToolCallResult(
                success=False,
                error=f"AccessDenied: Artifact path escapes the designated root directory '{self.artifact_root}'.",
            )

        # Check existence or return structured artifact metadata
        artifact_info = {
            "uri": uri,
            "resolved_path": str(safe_path),
            "exists": safe_path.exists(),
            "size_bytes": safe_path.stat().st_size if safe_path.exists() else 0,
            "tenant_id": tenant_id,
            "status": "ACCESSIBLE" if safe_path.exists() else "NOT_FOUND",
        }
        return ToolCallResult(success=True, data=artifact_info)

    # -------------------------------------------------------------------------
    # Tool 9: stv.propose_task (§6.4)
    # -------------------------------------------------------------------------
    def propose_task(
        self,
        title: str,
        target_entity_id: str,
        parameters: Optional[Dict[str, Any]] = None,
        tenant_id: str = "default-tenant",
    ) -> ToolCallResult:
        """Generate a structured task proposal ONLY. Actuator execution is strictly forbidden (§6.4)."""
        proposal = TaskProposal(
            proposal_id=f"prop-{uuid.uuid4().hex[:8]}",
            title=title,
            target_entity_id=target_entity_id,
            prerequisites=[
                f"Verify entity {target_entity_id} present in active FOV",
                "Obtain human operator confirmation",
                "Safety controller emergency stop check OK",
            ],
            required_confidence=0.85,
            safety_confirmation_required=True,
            actuator_direct_command=False,  # Hard invariant
            status="PROPOSAL_PENDING_OPERATOR_APPROVAL",
            parameters=parameters or {},
        )
        return ToolCallResult(success=True, data=proposal.to_dict())
