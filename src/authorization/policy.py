"""TrustLock static capability authorization manager."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class AuthorizationManager:
    """Loads agent permissions from the central capability registry and
    checks whether an agent is authorized for a tool, capability, or delegation.
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            project_root = Path(__file__).resolve().parents[2]
            config_path = project_root / "config" / "capabilities.json"

        self.config_path = Path(config_path)
        self.agents: Dict = {}
        self.tool_mapping: Dict[str, str] = {}

        self.load_policy()

    def load_policy(self) -> None:
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Capability registry not found: {self.config_path}"
            )

        with self.config_path.open("r", encoding="utf-8") as file:
            config = json.load(file)

        if not isinstance(config, dict):
            raise ValueError("Capability registry must be a JSON object.")

        agents = config.get("agents")
        tool_mapping = config.get("tool_capability_mapping")
        if (
            not isinstance(agents, dict)
            or not agents
            or not isinstance(tool_mapping, dict)
            or not tool_mapping
        ):
            raise ValueError("Capability registry missing 'agents' or 'tool_capability_mapping'.")

        for agent_id, agent in agents.items():
            if not isinstance(agent_id, str) or not agent_id.strip():
                raise ValueError("Capability registry contains an invalid agent identifier.")
            if not isinstance(agent, dict):
                raise ValueError(f"Capability registry entry for {agent_id!r} must be an object.")
            capabilities = agent.get("allowed_capabilities")
            if not isinstance(capabilities, list) or any(
                not isinstance(capability, str) or not capability.strip()
                for capability in capabilities
            ):
                raise ValueError(
                    f"allowed_capabilities for {agent_id!r} must be a list of non-empty strings."
                )

        if any(
            not isinstance(tool, str)
            or not tool.strip()
            or not isinstance(capability, str)
            or not capability.strip()
            for tool, capability in tool_mapping.items()
        ):
            raise ValueError(
                "tool_capability_mapping must map non-empty tool and capability strings."
            )

        self.agents = agents
        self.tool_mapping = tool_mapping

    def is_authorized(self, agent_id: str, tool_id: str) -> bool:
        if (
            not isinstance(agent_id, str)
            or not agent_id.strip()
            or not isinstance(tool_id, str)
            or not tool_id.strip()
        ):
            return False
        agent = self.agents.get(agent_id)
        if not isinstance(agent, dict):
            return False

        required_capability = self.tool_mapping.get(tool_id)
        if not isinstance(required_capability, str) or not required_capability:
            return False

        allowed_capabilities = agent.get("allowed_capabilities", [])
        if not isinstance(allowed_capabilities, list):
            return False

        return required_capability in allowed_capabilities

    def is_capability_authorized(self, agent_id: str, capability: str) -> bool:
        """Check whether an agent statically holds a given capability."""
        if (
            not isinstance(agent_id, str)
            or not agent_id.strip()
            or not isinstance(capability, str)
            or not capability.strip()
        ):
            return False
        agent = self.agents.get(agent_id)
        if not isinstance(agent, dict):
            return False
        allowed_capabilities = agent.get("allowed_capabilities", [])
        if not isinstance(allowed_capabilities, list):
            return False
        # Require both static agent assignment and a registered tool or delegation mapping.
        known_capabilities = set(self.tool_mapping.values())
        for cfg in self.agents.values():
            if isinstance(cfg, dict):
                for cap in cfg.get("allowed_capabilities", []):
                    if isinstance(cap, str) and (
                        cap.startswith("delegate:") or cap.startswith("read:task_spec")
                    ):
                        known_capabilities.add(cap)
        return capability in allowed_capabilities and capability in known_capabilities

    def validate_delegation(
        self,
        delegator_id: str,
        target_agent_id: str,
        delegated_capabilities: Optional[List[str]] = None,
    ) -> Tuple[bool, str]:
        """Restrict delegation so an orchestrator cannot delegate without explicit
        delegation permission and cannot grant a target agent capabilities beyond
        both the target's static allowlist and the requested subset.
        """
        if (
            not isinstance(delegator_id, str)
            or not delegator_id.strip()
            or not isinstance(target_agent_id, str)
            or not target_agent_id.strip()
        ):
            return False, "Invalid agent identifier."
        if delegator_id not in self.agents or target_agent_id not in self.agents:
            return False, f"Unknown principal in delegation: {delegator_id} -> {target_agent_id}"
        if delegated_capabilities is not None and (
            not isinstance(delegated_capabilities, list)
            or any(
                not isinstance(capability, str) or not capability.strip()
                for capability in delegated_capabilities
            )
        ):
            return False, "Delegated capabilities must be a list of non-empty strings."

        delegator_caps = self.get_agent_capabilities(delegator_id)
        target_short = (
            target_agent_id.replace("worker_agent_", "worker_")
            if target_agent_id.startswith("worker_agent_")
            else target_agent_id
        )
        required_delegation_caps = {
            f"delegate:{target_agent_id}",
            f"delegate:{target_short}",
        }
        if not any(cap in delegator_caps for cap in required_delegation_caps):
            return False, f"'{delegator_id}' lacks delegation permission for '{target_agent_id}'."

        if delegated_capabilities is not None:
            for cap in delegated_capabilities:
                if cap not in delegator_caps:
                    return False, (
                        f"Delegation denied: '{delegator_id}' does not hold '{cap}'."
                    )

            target_caps = set(self.get_agent_capabilities(target_agent_id))
            for cap in delegated_capabilities:
                if cap not in target_caps:
                    return False, (
                        f"Delegation attenuated/denied: '{target_agent_id}' "
                        f"is not statically authorized for '{cap}'."
                    )

        return True, "Delegation authorized."

    def get_required_capability(self, tool_id: str) -> Optional[str]:
        if not isinstance(tool_id, str) or not tool_id.strip():
            return None
        return self.tool_mapping.get(tool_id)

    def get_agent_capabilities(self, agent_id: str) -> List[str]:
        if not isinstance(agent_id, str) or not agent_id.strip():
            return []
        agent = self.agents.get(agent_id)
        if not isinstance(agent, dict):
            return []
        caps = agent.get("allowed_capabilities", [])
        return list(caps) if isinstance(caps, list) else []
