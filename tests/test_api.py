from fastapi.testclient import TestClient

from support_agent.api import create_app


def test_chat_and_approval_flow(agent):
    client = TestClient(create_app(agent))
    assert client.get("/health").json()["status"] == "ok"

    r = client.post("/chat", json={"message": "Refund ORD-1006 please"}).json()
    thread = r["thread_id"]
    assert r["pending_approval"]["order_id"] == "ORD-1006"

    # Conversation is locked until a specialist decides
    assert client.post("/chat", json={"message": "hello?", "thread_id": thread}).status_code == 409
    assert client.get(f"/approvals/{thread}").json()["amount"] == 1299.0

    r = client.post(f"/approvals/{thread}", json={"approved": True, "reviewer": "bob"}).json()
    assert r["refund"]["status"] == "issued"
    assert client.get(f"/approvals/{thread}").status_code == 404

    history = client.get(f"/threads/{thread}").json()
    assert [m["role"] for m in history["messages"]] == ["human", "ai"]


def test_validation(agent):
    client = TestClient(create_app(agent))
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.post("/approvals/nope", json={"approved": True}).status_code == 404
