"""High-level facade over the graph: one call per user turn, plus approval resume.

Used by the API, the CLI and the eval harness so they all exercise the exact same code path.
"""

import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from support_agent.config import Settings, get_settings
from support_agent.graph import build_graph
from support_agent.llm import Brain, get_brain
from support_agent.retrieval import HybridRetriever, build_retriever
from support_agent.tools import OrderStore

PENDING_MSG = (
    "This refund is above our automatic approval limit, so I've sent it to a support "
    "specialist for review. You'll get an update here, usually within one business day."
)


@dataclass
class TurnResult:
    thread_id: str
    answer: str
    intent: str | None
    citations: list[str]
    escalated: bool
    refund: dict | None
    pending_approval: dict | None  # the interrupt payload, if the graph is paused
    path: list[str]  # nodes visited this turn — handy for debugging and evals
    latency_ms: float
    tokens: dict = field(default_factory=dict)  # {model: {input_tokens, output_tokens, ...}}


class SupportAgent:
    def __init__(
        self,
        settings: Settings | None = None,
        brain: Brain | None = None,
        retriever: HybridRetriever | None = None,
        orders: OrderStore | None = None,
        checkpointer: Any = None,
    ):
        self.settings = settings or get_settings()
        self.brain = brain or get_brain(self.settings)
        self.retriever = retriever or build_retriever(self.settings)
        self.orders = orders or OrderStore(self.settings.data_dir / "orders.json")
        self.graph = build_graph(
            self.brain, self.retriever, self.orders, self.settings, checkpointer or InMemorySaver()
        )

    def chat(self, thread_id: str, message: str) -> TurnResult:
        return self._run(thread_id, {"messages": [HumanMessage(content=message)]})

    def resolve_approval(self, thread_id: str, approved: bool, reviewer: str = "human", note: str = "") -> TurnResult:
        if not self.pending_approval(thread_id):
            raise LookupError(f"Thread {thread_id!r} has no refund waiting for approval")
        return self._run(thread_id, Command(resume={"approved": approved, "reviewer": reviewer, "note": note}))

    def pending_approval(self, thread_id: str) -> dict | None:
        snapshot = self.graph.get_state(self._config(thread_id))
        for task in snapshot.tasks:
            for intr in task.interrupts:
                return intr.value
        return None

    def history(self, thread_id: str) -> list[dict]:
        state = self.graph.get_state(self._config(thread_id)).values
        return [{"role": m.type, "content": m.content} for m in state.get("messages", [])]

    def _config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def _run(self, thread_id: str, payload: Any) -> TurnResult:
        config = self._config(thread_id)
        path: list[str] = []
        start = time.perf_counter()
        with get_usage_metadata_callback() as usage:
            for update in self.graph.stream(payload, config, stream_mode="updates"):
                path.extend(k for k in update if not k.startswith("__"))
        latency_ms = (time.perf_counter() - start) * 1000

        values = self.graph.get_state(config).values
        pending = self.pending_approval(thread_id)
        return TurnResult(
            thread_id=thread_id,
            answer=PENDING_MSG if pending else values.get("answer", ""),
            intent=values.get("intent"),
            citations=values.get("citations", []),
            escalated=values.get("escalated", False),
            refund=values.get("refund"),
            pending_approval=pending,
            path=path,
            latency_ms=round(latency_ms, 1),
            tokens=dict(usage.usage_metadata),
        )
