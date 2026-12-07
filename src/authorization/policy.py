
import json
from pathlib import Path
from typing import Dict, List, Optional


class AuthorizationManager:
    """
    TrustLock static capability authorization manager.

    Loads agent permissions from the central capability registry
    and checks whether an agent is authorized to use a tool.
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            project_root = Path(__file__).resolve().parents[2]
            config_path = project_root / "config" / "capabilities.json"

        self.config_path = Path(config_path)
        self.agents: Dict = {}
        self.tool_mapping: Dict[str, str] = {}

        self.load_policy()

    def load_policy(self):
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Capability registry not found: {self.config_path}"
            )

        with self.config_path.open("r", encoding="utf-8") as file:
            config = json.load(file)

        self.agents = config.get("agents", {})
        self.tool_mapping = config.get("tool_capability_mapping", {})

    def is_authorized(self, agent_id: str, tool_id: str) -> bool:
        agent = self.agents.get(agent_id)

        if agent is None:
            return False

        required_capability = self.tool_mapping.get(tool_id)

        if required_capability is None:
            return False

        allowed_capabilities = agent.get("allowed_capabilities", [])

        return required_capability in allowed_capabilities

    def get_required_capability(self, tool_id: str) -> Optional[str]:
        return self.tool_mapping.get(tool_id)

    def get_agent_capabilities(self, agent_id: str) -> List[str]:
        agent = self.agents.get(agent_id)

        if agent is None:
            return []

        return agent.get("allowed_capabilities", [])
