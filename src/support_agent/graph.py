"""The support agent as a LangGraph state machine.

                      ┌─ policy ───────► retrieve ─► grade ─┬─► generate ─────┐
                      │                     ▲               ├─► rewrite ─┐    │
   ingest ─► route ───┤                     └───────────────┼────────────┘    │
                      │                                     └─► refuse ───────┤
                      ├─ order_status ─► order_status ─────────────────────────┤
                      ├─ refund ─► refund_check ─┬─► (≤ threshold) ────────────┤
                      │                          └─► human_approval ⏸ ─────────┤
                      ├─ escalate ─► escalate ─────────────────────────────────┤
                      └─ smalltalk ─► smalltalk ───────────────────────────────┴─► finalize
"""

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from support_agent import prompts
from support_agent.config import Settings
from support_agent.llm import Brain, extract_order_id
from support_agent.retrieval import HybridRetriever
from support_agent.tools import OrderStore


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    intent: str
    query: str
    documents: list[str]  # chunk IDs (kept serialisable for the Postgres checkpointer)
    rewrites: int
    order_id: str | None  # remembered across turns: "Where is ORD-1003?" → "refund it"
    refund: dict | None
    citations: list[str]
    escalated: bool
    answer: str


def build_graph(
    brain: Brain,
    retriever: HybridRetriever,
    orders: OrderStore,
    settings: Settings,
    checkpointer: Any = None,
):
    def ingest(state: AgentState) -> AgentState:
        question = str(state["messages"][-1].content)
        return {
            "question": question,
            "query": question,
            "order_id": extract_order_id(question) or state.get("order_id"),
            "documents": [],
            "rewrites": 0,
            "refund": None,
            "citations": [],
            "escalated": False,
            "answer": "",
        }

    def route(state: AgentState) -> AgentState:
        return {"intent": brain.classify(state["question"])}

    def pick_workflow(state: AgentState) -> str:
        return {
            "policy": "retrieve",
            "order_status": "order_status",
            "refund": "refund_check",
            "escalate": "escalate",
            "smalltalk": "smalltalk",
        }[state["intent"]]

    # ---- RAG branch (corrective: grade → rewrite once → refuse) ----
    def retrieve(state: AgentState) -> AgentState:
        hits = retriever.search(state["query"], k=settings.retrieval_top_k)
        return {"documents": [h.chunk.id for h in hits]}

    def grade(state: AgentState) -> AgentState:
        chunks = [retriever.chunks[i] for i in state["documents"]]
        relevant = brain.filter_relevant(state["question"], chunks)
        return {"documents": [c.id for c in relevant]}

    def after_grade(state: AgentState) -> Literal["generate", "rewrite", "refuse"]:
        if state["documents"]:
            return "generate"
        if state["rewrites"] < settings.max_query_rewrites:
            return "rewrite"
        return "refuse"

    def rewrite(state: AgentState) -> AgentState:
        return {"query": brain.rewrite(state["question"]), "rewrites": state["rewrites"] + 1}

    def generate(state: AgentState) -> AgentState:
        chunks = [retriever.chunks[i] for i in state["documents"]]
        ans = brain.answer(state["question"], chunks)
        return {"answer": ans.text, "citations": ans.citations}

    def refuse(state: AgentState) -> AgentState:
        return {"answer": prompts.REFUSAL}

    # ---- Tool branches ----
    def order_status(state: AgentState) -> AgentState:
        order_id = state.get("order_id")
        if not order_id:
            return {"answer": "Sure — what's your order ID? It looks like ORD-1234."}
        order = orders.lookup_order(order_id)
        if not order:
            return {"answer": f"I couldn't find order {order_id}. Could you double-check the ID?"}
        status = order["status"]
        detail = f", delivered on {order['delivered_on']}" if order.get("delivered_on") else ""
        return {"answer": f"Order {order_id} ({order['item']}) is currently **{status}**{detail}."}

    def refund_check(state: AgentState) -> AgentState:
        order_id = state.get("order_id")
        if not order_id:
            return {"answer": "I can help with that. What's the order ID? It looks like ORD-1234."}
        order = orders.lookup_order(order_id)
        if not order:
            return {"answer": f"I couldn't find order {order_id}. Could you double-check the ID?"}
        verdict = orders.check_refund_eligibility(order)
        if not verdict.eligible:
            cites = " ".join(f"[{p}]" for p in verdict.policy_ids)
            return {
                "refund": {"status": "ineligible", "order_id": order_id, "reason": verdict.reason},
                "answer": f"I'm sorry, order {order_id} isn't eligible for a refund. {verdict.reason} {cites}",
                "citations": verdict.policy_ids,
            }
        refund = {"order_id": order_id, "amount": order["amount"], "currency": order["currency"], "reason": verdict.reason}
        if order["amount"] > settings.refund_approval_threshold:
            return {"refund": {**refund, "status": "pending_approval"}, "citations": verdict.policy_ids}
        record = orders.issue_refund(order_id, order["amount"], approved_by="auto")
        return {
            "refund": {**refund, **record, "status": "issued"},
            "citations": verdict.policy_ids,
            "answer": _refund_issued_msg(order, record, verdict.policy_ids),
        }

    def after_refund_check(state: AgentState) -> Literal["human_approval", "finalize"]:
        refund = state.get("refund") or {}
        return "human_approval" if refund.get("status") == "pending_approval" else "finalize"

    def human_approval(state: AgentState) -> AgentState:
        refund = state["refund"]
        # Pauses the graph; state is checkpointed. Resumed via Command(resume={...}).
        decision = interrupt(
            {
                "type": "refund_approval",
                "order_id": refund["order_id"],
                "amount": refund["amount"],
                "currency": refund["currency"],
                "threshold": settings.refund_approval_threshold,
                "reason": refund["reason"],
            }
        )
        order = orders.lookup_order(refund["order_id"])
        if decision.get("approved"):
            record = orders.issue_refund(refund["order_id"], refund["amount"], approved_by=decision.get("reviewer", "human"))
            return {
                "refund": {**refund, **record, "status": "issued"},
                "answer": _refund_issued_msg(order, record, state.get("citations", [])),
            }
        note = decision.get("note") or "A specialist reviewed the request and couldn't approve it."
        return {
            "refund": {**refund, "status": "denied", "note": note},
            "answer": f"Your refund request for order {refund['order_id']} was reviewed and not approved. {note}",
        }

    def escalate(state: AgentState) -> AgentState:
        return {
            "escalated": True,
            "answer": "I've passed this conversation to a human support agent. They'll reply here shortly.",
        }

    def smalltalk(state: AgentState) -> AgentState:
        return {"answer": "Hi! I can help with orders, returns, refunds, shipping and warranty. What do you need?"}

    def finalize(state: AgentState) -> AgentState:
        return {"messages": [AIMessage(content=state["answer"])]}

    g = StateGraph(AgentState)
    for name, fn in [
        ("ingest", ingest), ("route", route), ("retrieve", retrieve), ("grade", grade),
        ("rewrite", rewrite), ("generate", generate), ("refuse", refuse),
        ("order_status", order_status), ("refund_check", refund_check),
        ("human_approval", human_approval), ("escalate", escalate),
        ("smalltalk", smalltalk), ("finalize", finalize),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "ingest")
    g.add_edge("ingest", "route")
    g.add_conditional_edges("route", pick_workflow)
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade)
    g.add_edge("rewrite", "retrieve")
    g.add_conditional_edges("refund_check", after_refund_check)
    for terminal in ("generate", "refuse", "order_status", "human_approval", "escalate", "smalltalk"):
        g.add_edge(terminal, "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


def _refund_issued_msg(order: dict, record: dict, policy_ids: list[str]) -> str:
    cites = " ".join(f"[{p}]" for p in ["refunds#refund-timeline", *policy_ids])
    return (
        f"Done — refund {record['refund_id']} for {order['currency']} {record['amount']:.0f} "
        f"on order {order['order_id']} ({order['item']}) has been issued. It reaches your original "
        f"payment method within 5 to 7 business days after inspection. {cites}"
    )
