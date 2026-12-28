"""TrustLock Adaptive Capability Enforcer."""

from threading import RLock
from typing import Dict, List, Optional, Tuple

from src.authorization.policy import AuthorizationManager
from src.telemetry.logger import (
    TelemetryLogger,
    is_valid_session_id,
    require_session_id,
)
from src.telemetry.schema import OperationType, OutcomeType, TelemetryEvent


class CapabilityEnforcer:
    """Thread-safe pre-execution capability enforcement and session revocation manager."""

    def __init__(
        self,
        logger: TelemetryLogger,
        authorization: Optional[AuthorizationManager] = None,
    ):
        self.logger = logger
        self.authorization = authorization or AuthorizationManager()
        self.lock = RLock()
        self.revoked_capabilities: Dict[Tuple[str, str, str], bool] = {}

    def is_capability_revoked(
        self,
        session_id: str,
        agent_id: str,
        capability: str,
    ) -> bool:
        if not (
            is_valid_session_id(session_id)
            and isinstance(agent_id, str)
            and bool(agent_id.strip())
            and isinstance(capability, str)
            and bool(capability.strip())
        ):
            return True
        with self.lock:
            return self.revoked_capabilities.get(
                (session_id, agent_id, capability), False
            )

    def is_tool_allowed(
        self,
        session_id: str,
        agent_id: str,
        tool_id: str,
    ) -> bool:
        with self.lock:
            if not is_valid_session_id(session_id):
                return False
            capability = self.authorization.get_required_capability(tool_id)
            if capability is None:
                return False
            if not self.authorization.is_authorized(agent_id, tool_id):
                return False
            if self.is_capability_revoked(session_id, agent_id, capability):
                return False
            return True

    def revoke_capability(
        self,
        session_id: str,
        agent_id: str,
        capability: str,
        reason: Optional[str] = None,
        log_event: bool = True,
    ) -> None:
        require_session_id(session_id)
        if not (
            isinstance(agent_id, str)
            and bool(agent_id.strip())
            and isinstance(capability, str)
            and bool(capability.strip())
        ):
            raise ValueError("session_id, agent_id, and capability must be non-empty strings.")
        with self.lock:
            self.revoked_capabilities[(session_id, agent_id, capability)] = True
            if log_event:
                self.logger.log(
                    TelemetryEvent(
                        session_id=session_id,
                        agent_id="enforcer",
                        operation=OperationType.POLICY_ENFORCEMENT,
                        requested_capability=capability,
                        granted_capability=False,
                        outcome=OutcomeType.BLOCKED,
                        text_context=(
                            reason
                            or f"REVOCATION: Capability '{capability}' revoked for '{agent_id}'."
                        ),
                        metadata={
                            "action": "REVOKE_CAPABILITY",
                            "target_agent": agent_id,
                            "capability": capability,
                        },
                    )
                )

    def restore_capability(
        self,
        session_id: str,
        agent_id: str,
        capability: str,
    ) -> bool:
        if not (
            is_valid_session_id(session_id)
            and isinstance(agent_id, str)
            and bool(agent_id.strip())
            and isinstance(capability, str)
            and bool(capability.strip())
        ):
            return False
        with self.lock:
            key = (session_id, agent_id, capability)
            if not self.revoked_capabilities.get(key, False):
                return False

            authorized = any(
                self.authorization.get_required_capability(tool) == capability
                and self.authorization.is_authorized(agent_id, tool)
                for tool in self.authorization.tool_mapping
            )
            if not authorized or not self.authorization.is_capability_authorized(agent_id, capability):
                return False

            del self.revoked_capabilities[key]
            self.logger.log(
                TelemetryEvent(
                    session_id=session_id,
                    agent_id="enforcer",
                    operation=OperationType.POLICY_ENFORCEMENT,
                    requested_capability=capability,
                    granted_capability=True,
                    outcome=OutcomeType.SUCCESS,
                    text_context=f"Capability '{capability}' restored for '{agent_id}'.",
                    metadata={
                        "action": "RESTORE_CAPABILITY",
                        "target_agent": agent_id,
                        "capability": capability,
                    },
                )
            )
            return True

    def get_revoked_capabilities(self, session_id: str) -> List[str]:
        require_session_id(session_id)
        with self.lock:
            return [
                capability
                for (rev_session, _agent, capability), revoked in self.revoked_capabilities.items()
                if revoked and rev_session == session_id
            ]
