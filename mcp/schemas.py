"""SpaceTeknopoliVision (STV) MCP Bridge - Data Schemas and Record Models.
Conforms to Master Plan (21 October 2026) Section 6.3 & Section 6.4.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class STVEventPayload:
    """Standardized event payload for Qdrant vector storage (§6.3)."""
    tenant_id: str
    session_id: str
    event_type: str
    entity_id: str
    timestamp_ns: int
    model_version: str
    embedding_model: str = "embeddinggemma"
    privacy_class: str = "internal"
    source_uri: str = ""
    map_id: Optional[str] = None
    summary_text: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QdrantPointRecord:
    """Full point record adhering to Qdrant vector & payload model (§6.3)."""
    id: str
    vector: List[float]
    payload: Dict[str, Any]

    @classmethod
    def create(
        cls,
        vector: List[float],
        payload: STVEventPayload,
        point_id: Optional[str] = None,
    ) -> "QdrantPointRecord":
        return cls(
            id=point_id or str(uuid.uuid4()),
            vector=vector,
            payload=payload.to_dict(),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "vector": self.vector,
            "payload": self.payload,
        }


@dataclass
class ToolCallResult:
    """Standard MCP tool execution result (§6.4)."""
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HealthStatus:
    """Runtime and device health status for stv.get_health (§6.4)."""
    status: str  # "healthy", "degraded", "unavailable"
    version: str
    device_backend: str
    active_streams_count: int
    robotics_status: str
    supported_tools: List[str]
    read_only: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StreamMetadata:
    """Stream metadata for stv.list_streams (§6.4)."""
    stream_id: str
    tenant_id: str
    status: str
    fps: float
    resolution: str
    has_depth: bool
    is_metric_depth: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TaskProposal:
    """Advisory task proposal for stv.propose_task (§6.4)."""
    proposal_id: str
    title: str
    target_entity_id: str
    prerequisites: List[str]
    required_confidence: float
    safety_confirmation_required: bool = True
    actuator_direct_command: bool = False  # Strictly False by invariant
    status: str = "PROPOSAL_PENDING_OPERATOR_APPROVAL"
    parameters: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
