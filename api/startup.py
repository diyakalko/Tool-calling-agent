# api/startup.py
import asyncio
import importlib
import logging
import os
import pkgutil
import signal
from typing import Optional

from llm.llm_wrapper import LLMWrapper
from agents.agent import Agent, ToolRegistry
from .queue import QueueItem, queue_processor

logger = logging.getLogger("api.startup")


def load_tools_from_package(registry: ToolRegistry, package_name: str = "tools") -> None:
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
        except Exception:
            logger.exception("Failed to import tool module %s", full_name)


def startup_event(app) -> None:
    """
    Synchronous wrapper called by FastAPI event system to initialize model and queue.
    This function returns immediately; it schedules the async queue worker in the event loop.
    """
    # config
    model_path = os.environ.get("MCP_MODEL_PATH", "./gguf/phi3.5-phunction-q5-k-m.gguf")
    n_ctx_env = os.environ.get("MCP_N_CTX")
    n_ctx = int(n_ctx_env) if n_ctx_env and n_ctx_env.isdigit() else None
    max_steps = int(os.environ.get("MCP_AGENT_MAX_STEPS", "8"))

    logger.info("Starting startup_event: loading LLM, registry and agent")

    # create objects (blocking model init happens here)
    app.state.llm = LLMWrapper(model_path=model_path, n_ctx=n_ctx)
    app.state.registry = ToolRegistry()
    load_tools_from_package(app.state.registry, "tools")
    app.state.agent = Agent(llm=app.state.llm, registry=app.state.registry, max_steps=max_steps)

    # create queue and start background processor in running loop
    loop = asyncio.get_event_loop()
    app.state.request_queue = asyncio.Queue()
    app.state.llm_lock = asyncio.Lock()
    app.state._queue_task = loop.create_task(queue_processor(app.state))

    # optional signal handler registration (best-effort)
    try:
        for sig in ("SIGINT", "SIGTERM"):
            loop.add_signal_handler(getattr(signal, sig), lambda s=sig: logger.info("Signal received: %s", s))
    except NotImplementedError:
        # some event loops (esp on Windows) may not support add_signal_handler
        pass

    logger.info("Startup complete")


def shutdown_event(app) -> None:
    logger.info("Shutdown: cancelling background queue")
    task = getattr(app.state, "_queue_task", None)
    queue = getattr(app.state, "request_queue", None)

    if task:
        task.cancel()

    # drain queue
    if queue:
        while not queue.empty():
            try:
                it = queue.get_nowait()
                if isinstance(it, QueueItem) and not it.future.done():
                    it.future.cancel()
                queue.task_done()
            except Exception:
                break

    logger.info("Shutdown complete")
