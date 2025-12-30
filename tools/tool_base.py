# tools/tool_base.py
from typing import Any, Dict


class BaseTool:
    """
    Minimal base class for tools.
    Subclass and implement `run(**kwargs)` and set:
      - name: str
      - description: str
      - parameters: Dict[str, str] (optional)
    """

    name: str = "base_tool"
    description: str = "Base tool"
    parameters: Dict[str, str] = {}

    def run(self, **kwargs) -> Any:
        raise NotImplementedError("Tool must implement run(**kwargs)")

    def schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }
