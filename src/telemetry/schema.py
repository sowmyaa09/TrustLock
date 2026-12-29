
from datetime import datetime, timezone
from enum import Enum
from typing import Optional, Dict, Any
from time import perf_counter_ns

from pydantic import BaseModel, Field


class OperationType(str, Enum):
    AGENT_MESSAGE = "AGENT_MESSAGE"
    TOOL_INVOCATION = "TOOL_INVOCATION"
    TOOL_RESPONSE = "TOOL_RESPONSE"
    CAPABILITY_CHECK = "CAPABILITY_CHECK"
    POLICY_ENFORCEMENT = "POLICY_ENFORCEMENT"
    RISK_EVALUATION = "RISK_EVALUATION"


class OutcomeType(str, Enum):
    SUCCESS = "SUCCESS"
    BLOCKED = "BLOCKED"
    REALIGNED = "REALIGNED"
    FAILED = "FAILED"
    PENDING = "PENDING"


class TelemetryEvent(BaseModel):
    """Structured Telemetry Model for M2M Agentic Interactions."""

    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    monotonic_ns: int = Field(
        default_factory=perf_counter_ns,
        description="High-resolution monotonic timestamp for temporal analysis"
    )

    session_id: str = Field(..., description="Unique run/session ID")
    agent_id: str = Field(..., description="ID of the acting agent")

    parent_agent: Optional[str] = Field(
        default=None, description="ID of parent/delegating agent if applicable"
    )

    tool_id: Optional[str] = Field(
        default=None, description="ID of invoked tool if applicable"
    )

    operation: OperationType = Field(..., description="Type of operation performed")

    requested_capability: Optional[str] = Field(
        default=None, description="Capability requested for operation/tool"
    )

    granted_capability: bool = Field(
        default=True, description="Whether capability check was granted"
    )

    outcome: OutcomeType = Field(
        default=OutcomeType.SUCCESS, description="Result outcome of operation"
    )

    text_context: str = Field(
        default="",
        description="Observable agent message, tool input/output, or context summary (NO private chain-of-thought)",
    )

    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metrics, graph transition tags, or risk scores",
    )


def validate_telemetry_event(event: Any) -> TelemetryEvent:
    """Validate event fields and identity-bearing metadata at trust boundaries."""
    if not isinstance(event, TelemetryEvent):
        raise TypeError("event must be a TelemetryEvent.")

    TelemetryEvent.model_validate(
        {
            name: getattr(event, name)
            for name in TelemetryEvent.model_fields
        },
        strict=True,
    )

    try:
        timestamp = datetime.fromisoformat(event.timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("timestamp must be a valid ISO-8601 value.") from exc
    if timestamp.utcoffset() is None:
        raise ValueError("timestamp must include a timezone.")
    if event.monotonic_ns < 0:
        raise ValueError("monotonic_ns must not be negative.")

    for field_name in ("session_id", "agent_id"):
        value = getattr(event, field_name)
        if not value.strip():
            raise ValueError(f"{field_name} must be a non-empty, non-whitespace string.")

    for field_name in ("parent_agent", "tool_id", "requested_capability"):
        value = getattr(event, field_name)
        if value is not None and not value.strip():
            raise ValueError(f"{field_name} must not be empty or whitespace-only.")

    target_agent = event.metadata.get("target_agent")
    if target_agent is not None and (
        not isinstance(target_agent, str) or not target_agent.strip()
    ):
        raise ValueError("metadata.target_agent must be a non-empty string when provided.")

    if (
        "delegation_authorized" in event.metadata
        and not isinstance(event.metadata["delegation_authorized"], bool)
    ):
        raise ValueError("metadata.delegation_authorized must be a boolean.")

    return event
