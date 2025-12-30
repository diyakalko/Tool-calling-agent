# api/queue.py
import asyncio
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("api.queue")


@dataclass
class QueueItem:
    query: str
    future: asyncio.Future
    session_id: Optional[str] = None


async def queue_processor(state) -> None:
    """
    Continuously process items from state.request_queue. Each item will call the Agent.run
    inside run_in_executor so the event loop is not blocked by CPU-bound LLM work.
    `state` is the FastAPI app.state object (must contain agent, request_queue, llm_lock).
    """
    queue: asyncio.Queue = state.request_queue
    loop = asyncio.get_running_loop()

    logger.info("Queue processor started")
    while True:
        try:
            item: QueueItem = await queue.get()
        except asyncio.CancelledError:
            logger.info("Queue processor cancelled, shutting down")
            return

        if item is None:
            queue.task_done()
            continue

        try:
            # guard to be safe: ensure only one inference at a time in this process
            async with state.llm_lock:
                # run agent.run in default executor (a thread) so CPU work does not block loop
                result = await loop.run_in_executor(None, state.agent.run, item.query)

            if not item.future.cancelled():
                item.future.set_result(result)
        except Exception as e:
            logger.exception("Error processing queue item: %s", e)
            if not item.future.cancelled():
                item.future.set_exception(e)
        finally:
            queue.task_done()
