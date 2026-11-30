import pytest


def test_policy_question_is_answered_with_citations(agent):
    r = agent.chat("t1", "How long do refunds take to arrive?")
    assert r.intent == "policy"
    assert "refunds#refund-timeline" in r.citations
    assert "business days" in r.answer
    assert r.path[:3] == ["ingest", "route", "retrieve"]


def test_out_of_scope_question_is_refused_after_one_rewrite(agent):
    r = agent.chat("t2", "What is the capital of France?")
    assert r.citations == []
    assert "couldn't find" in r.answer
    assert r.path.count("retrieve") == 2  # corrective RAG: one rewrite, then refuse
    assert "refuse" in r.path


def test_order_status_uses_lookup_tool(agent):
    r = agent.chat("t3", "Where is my order ORD-1003?")
    assert r.intent == "order_status"
    assert "shipped" in r.answer


def test_small_refund_is_auto_approved(agent, orders):
    r = agent.chat("t4", "I want a refund for ORD-1002")  # 49 INR, below threshold
    assert r.refund["status"] == "issued"
    assert r.pending_approval is None
    assert orders.refunds_issued[-1]["approved_by"] == "auto"


def test_large_refund_pauses_for_human_then_resumes(agent, orders):
    r = agent.chat("t5", "Please refund ORD-1001")  # 799 INR — below threshold
    assert r.refund["status"] == "issued"

    r = agent.chat("t6", "I'd like a refund for order ORD-1006")  # 1299 INR, processing
    assert r.pending_approval == {
        "type": "refund_approval",
        "order_id": "ORD-1006",
        "amount": 1299.0,
        "currency": "INR",
        "threshold": 1000,
        "reason": "The order hasn't shipped yet, so it can be cancelled for a full refund.",
    }
    assert "specialist" in r.answer
    issued_before = len(orders.refunds_issued)

    r = agent.resolve_approval("t6", approved=True, reviewer="alice")
    assert r.pending_approval is None
    assert r.refund["status"] == "issued"
    assert len(orders.refunds_issued) == issued_before + 1
    assert orders.refunds_issued[-1]["approved_by"] == "alice"


def test_denied_refund_is_not_issued(agent, orders):
    agent.chat("t7", "refund ORD-1006 please")
    r = agent.resolve_approval("t7", approved=False, note="Order was already packed.")
    assert r.refund["status"] == "denied"
    assert "already packed" in r.answer
    assert orders.refunds_issued == []


def test_ineligible_refunds_explain_policy(agent):
    old = agent.chat("t8", "I want a refund for ORD-1004")  # delivered 76 days ago
    assert old.refund["status"] == "ineligible"
    assert "returns#return-window" in old.citations

    final = agent.chat("t9", "I want my money back for ORD-1005")  # final sale
    assert final.refund["status"] == "ineligible"
    assert "returns#non-returnable-items" in final.citations


def test_order_id_is_remembered_across_turns(agent):
    agent.chat("t10", "Where is ORD-1002?")
    r = agent.chat("t10", "Ok, I want a refund for it")
    assert r.refund["order_id"] == "ORD-1002"
    assert len(agent.history("t10")) == 4


def test_refund_without_order_id_asks_for_it(agent):
    r = agent.chat("t11", "I want a refund")
    assert "order ID" in r.answer
    assert r.refund is None


def test_escalation(agent):
    r = agent.chat("t12", "This is ridiculous, let me speak to a manager")
    assert r.intent == "escalate"
    assert r.escalated


def test_resolving_without_pending_approval_raises(agent):
    agent.chat("t13", "hello")
    with pytest.raises(LookupError):
        agent.resolve_approval("t13", approved=True)
