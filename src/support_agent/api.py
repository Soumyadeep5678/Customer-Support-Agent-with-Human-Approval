"""FastAPI service.

POST /chat                         send a message (creates a thread if none given)
GET  /threads/{id}                 conversation history + pending approval, if any
GET  /approvals/{id}               what the reviewer is being asked to approve
POST /approvals/{id}               approve / deny a paused refund (human-in-the-loop)
GET  /health
"""

import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from support_agent.agent import SupportAgent
from support_agent.checkpoint import open_checkpointer
from support_agent.config import get_settings


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    approved: bool
    reviewer: str = "support-specialist"
    note: str = ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    with open_checkpointer(settings) as checkpointer:
        app.state.agent = SupportAgent(settings=settings, checkpointer=checkpointer)
        yield


def create_app(agent: SupportAgent | None = None) -> FastAPI:
    """Pass `agent` to inject a pre-built one (tests); otherwise it's built at startup."""
    if agent is None:
        app = FastAPI(title="Support Agent", lifespan=lifespan)
    else:
        app = FastAPI(title="Support Agent")
        app.state.agent = agent

    def get_agent(request: Request) -> SupportAgent:
        return request.app.state.agent

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "llm_provider": get_agent(request).settings.llm_provider}

    @app.post("/chat")
    def chat(body: ChatRequest, request: Request):
        thread_id = body.thread_id or uuid.uuid4().hex
        agent = get_agent(request)
        if agent.pending_approval(thread_id):
            raise HTTPException(409, "This conversation is waiting for a refund approval.")
        return asdict(agent.chat(thread_id, body.message))

    @app.get("/threads/{thread_id}")
    def thread(thread_id: str, request: Request):
        agent = get_agent(request)
        return {"messages": agent.history(thread_id), "pending_approval": agent.pending_approval(thread_id)}

    @app.get("/approvals/{thread_id}")
    def get_approval(thread_id: str, request: Request):
        pending = get_agent(request).pending_approval(thread_id)
        if not pending:
            raise HTTPException(404, "Nothing waiting for approval on this thread.")
        return pending

    @app.post("/approvals/{thread_id}")
    def resolve(thread_id: str, body: ApprovalRequest, request: Request):
        try:
            result = get_agent(request).resolve_approval(thread_id, body.approved, body.reviewer, body.note)
        except LookupError as e:
            raise HTTPException(404, str(e)) from e
        return asdict(result)

    return app


app = create_app()  # the agent itself is built in `lifespan`, at server startup
