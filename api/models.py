# api/models.py
from typing import Optional
from pydantic import BaseModel


class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    timeout: Optional[int] = 300
    enqueue: Optional[bool] = True


class QueryResponse(BaseModel):
    answer: Optional[str] = None
    status: str
    queued_position: Optional[int] = None
