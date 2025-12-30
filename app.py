import os
import logging
from fastapi import FastAPI
from pydantic import BaseModel

from llm.llm_wrapper import LLMWrapper
from agents.agent import Agent, ToolRegistry
from main import load_tools_from_package  # reuse your utility

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Modular Agent API")

# ---------- Startup: load model, tools, agent ----------

model_path = os.environ.get("MCP_MODEL_PATH", "./gguf/phi3.5-phunction-q5-k-m.gguf")
n_ctx_env = os.environ.get("MCP_N_CTX")
n_ctx = int(n_ctx_env) if n_ctx_env and n_ctx_env.isdigit() else None

llm = LLMWrapper(model_path=model_path, n_ctx=n_ctx)

registry = ToolRegistry()
load_tools_from_package(registry, "tools")

agent = Agent(llm=llm, registry=registry, max_steps=8)


# ---------- Request/Response Models ----------

class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str


# ---------- API Endpoints ----------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/tools")
def list_tools():
    return registry.schema()


@app.post("/query", response_model=QueryResponse)
def run_agent(req: QueryRequest):
    answer = agent.run(req.query)
    return QueryResponse(answer=answer)
