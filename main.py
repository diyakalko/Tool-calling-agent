# main.py
import logging
import os
import pkgutil
import importlib
from llm.llm_wrapper import LLMWrapper
from agents.agent import Agent, ToolRegistry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_tools_from_package(registry: ToolRegistry, package_name: str = "tools"):
    """
    Dynamically import modules in the tools package and register module-level `tool` exports.
    """
    package = importlib.import_module(package_name)
    package_path = os.path.dirname(package.__file__)

    for finder, name, ispkg in pkgutil.iter_modules([package_path]):
        full_name = f"{package_name}.{name}"
        try:
            module = importlib.import_module(full_name)
            if hasattr(module, "tool"):
                registry.register(module.tool)
                logger.info("Registered tool: %s", module.tool.name)
            else:
                logger.debug("Module %s has no `tool` export; skipping.", full_name)
        except Exception as e:
            logger.exception("Failed to import tool module %s: %s", full_name, e)


def main():
    model_path = os.environ.get("MCP_MODEL_PATH", "./gguf/phi3.5-phunction-q5-k-m.gguf")
    # MCP_N_CTX can override, otherwise LLM wrapper uses default 131072
    n_ctx_env = os.environ.get("MCP_N_CTX")
    n_ctx = int(n_ctx_env) if n_ctx_env and n_ctx_env.isdigit() else None

    llm = LLMWrapper(model_path=model_path, n_ctx=n_ctx)

    registry = ToolRegistry()
    load_tools_from_package(registry, "tools")

    agent = Agent(llm=llm, registry=registry, max_steps=8)

    print("--- Starting Multi-Task Agent ---")
    # initial example query
    example = "What is the current time ?"
    print("Example query:", example)
    print("Agent:", agent.run(example))

    # interactive loop
    try:
        while True:
            q = input("\nYou: ").strip()
            if not q:
                continue
            if q.lower() in ("exit", "quit"):
                break
            print("Agent:", agent.run(q))
    except (KeyboardInterrupt, EOFError):
        print("\nExiting.")


if __name__ == "__main__":
    main()
