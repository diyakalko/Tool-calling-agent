# api/routes.py
import asyncio
import json
import logging
from fastapi import APIRouter, HTTPException, Request

from .models import QueryRequest, QueryResponse
from .queue import QueueItem

logger = logging.getLogger("api.routes")
router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/tools")
async def list_tools(request: Request):
    registry = getattr(request.app.state, "registry", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Registry not initialized")
    return {"tools": registry.schema()}


@router.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest, request: Request):
    """
    Submit a query. By default the request is queued (enqueue=True).
    The response waits for the queued result up to `timeout` seconds.
    """
    app_state = request.app.state
    agent = getattr(app_state, "agent", None)
    request_queue = getattr(app_state, "request_queue", None)
    if agent is None or request_queue is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()
    item = QueueItem(query=req.query, future=fut, session_id=req.session_id)

    await request_queue.put(item)
    queued_pos = request_queue.qsize()

    if not req.enqueue:
        return QueryResponse(answer=None, status="queued", queued_position=queued_pos)

    try:
        answer = await asyncio.wait_for(fut, timeout=req.timeout)
        return QueryResponse(answer=answer, status="done", queued_position=None)
    except asyncio.TimeoutError:
        return QueryResponse(answer=None, status="timeout", queued_position=queued_pos)
    except Exception as e:
        logger.exception("Query processing failed")
        raise HTTPException(status_code=500, detail=str(e))
