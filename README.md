# Support Agent — LangGraph customer-support agent that knows when to escalate

A customer-support AI agent for a fictional electronics store (Kestrel Electronics). It answers
policy questions **with citations**, looks up orders, issues refunds, and **pauses for human
approval** before any refund above a threshold. It refuses instead of guessing when the policy
docs don't cover a question, and it is measured by an eval harness that gates CI.

**Stack:** Python · LangGraph · LangChain · Retrieval-Augmented Generation (RAG) · hybrid search
(BM25 + embeddings, Reciprocal Rank Fusion) · PostgreSQL + pgvector · OpenAI / Azure OpenAI ·
FastAPI · Docker · GitHub Actions CI · pytest

## Why this project

Customer service is the most common production use of AI agents. The hard parts aren't
"chat with documents" — they're knowing **when not to answer**, **which actions are risky**, and
**proving the agent works**. This project focuses on those three.

## Architecture

```
                      ┌─ policy ───────► retrieve ─► grade ─┬─► generate ─────┐
                      │                     ▲               ├─► rewrite ─┐    │
   ingest ─► route ───┤                     └───────────────┼────────────┘    │
                      │                                     └─► refuse ───────┤
                      ├─ order_status ─► order_status ─────────────────────────┤
                      ├─ refund ─► refund_check ─┬─► (≤ threshold) ────────────┤
                      │                          └─► human_approval ⏸ ─────────┤
                      ├─ escalate ─► escalate ─────────────────────────────────┤
                      └─ smalltalk ─► smalltalk ───────────────────────────────┴─► finalize
```

| Piece | What it does | Where |
|---|---|---|
| Router | Classifies each message into one of 5 workflows (structured output) | `graph.py`, `llm.py` |
| Corrective RAG | Hybrid retrieval → LLM relevance grading → one query rewrite → refuse if still nothing | `graph.py`, `retrieval/` |
| Hybrid search | BM25 + vector search fused with RRF; pgvector in Postgres, numpy in memory | `retrieval/hybrid.py`, `retrieval/vector.py` |
| Tools with risk tiers | `lookup_order` (low risk) runs freely; `issue_refund` (high risk) is threshold-gated | `tools.py` |
| Human-in-the-loop | LangGraph `interrupt()` pauses the graph; a specialist approves/denies via API | `graph.py`, `api.py` |
| Memory | Checkpointer per thread (Postgres or in-memory); order IDs carry across turns | `checkpoint.py` |
| Evals | 26 labeled scenarios, binary checks per failure mode, CI gate | `evals/` |

## Design decisions

- **One `Brain` interface, two implementations.** Every LLM decision (route, grade, rewrite,
  answer) goes through `Brain`. `LLMBrain` uses OpenAI/Azure with structured output;
  `FakeBrain` is deterministic heuristics. Tests and the CI eval gate run offline, free and
  reproducibly; the same scenarios run against the real model when a key is set.
- **Eligibility rules are code, not prompts.** Return windows and final-sale rules decide whether
  money moves, so they live in `tools.py` and are unit-tested. The LLM never decides a refund.
- **Refuse rather than hallucinate.** If no retrieved passage is graded relevant after one
  rewrite, the agent says it doesn't know and offers a human.
- **Citations are validated.** Only citation IDs that match retrieved passages are kept.
- **No side effects before `interrupt()`.** On resume LangGraph re-runs the node, so the refund
  is only issued after the human decision.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # LLM_PROVIDER=fake works with no API key
pytest -q                        # unit + API tests
python -m evals.run_evals        # eval report
python -m support_agent.cli      # chat in the terminal (you play the approving specialist)
uvicorn support_agent.api:app --reload   # API at http://localhost:8000/docs
```

With Postgres + pgvector (persistent memory and vector store):

```bash
docker compose up --build
```

To use a real model, set `LLM_PROVIDER=openai` and `OPENAI_API_KEY` (or the `AZURE_OPENAI_*`
variables with `LLM_PROVIDER=azure`) in `.env`.

### API

| Method | Path | Purpose |
|---|---|---|
| POST | `/chat` | `{"message": "...", "thread_id": "optional"}` |
| GET | `/threads/{id}` | History and any pending approval |
| GET | `/approvals/{id}` | What the specialist is asked to approve |
| POST | `/approvals/{id}` | `{"approved": true, "reviewer": "name", "note": ""}` |

## Evaluation

`evals/scenarios.jsonl` holds labeled scenarios across policy questions, out-of-scope
questions, order lookups, refunds (auto, approved, denied, ineligible), multi-turn memory and
escalation. Each scenario is scored with binary checks: routing, citation, content, refusal,
refund decision, HITL and escalation.

| Metric | Offline `FakeBrain` | OpenAI (`gpt-4o-mini`) |
|---|---|---|
| Task success rate | 92% (24/26) | _run `LLM_PROVIDER=openai python -m evals.run_evals`_ |
| Routing | 100% | |
| Citation | 83% | |
| Refusal (out of scope) | 100% | |
| Refund decision | 100% | |
| HITL | 100% | |
| Latency p50 / p95 | 1 / 2 ms | |
| Tokens per run | 0 | |

### Known failure modes (offline brain)

- **pol-01** "How many days do I have to return something?" — extractive answering picks the
  "how to start a return" section over "return window". Keyword overlap can't tell them apart.
- **pol-06** "My parcel is late by a week" — the policy says "delayed", so lexical grading
  rejects every passage and the agent refuses.

Both are semantic-matching failures that the LLM grader is meant to fix — compare the two
columns above once you run the LLM evals.

## Roadmap

- [ ] Run LLM evals and fill the table; add a single-prompt RAG **baseline** for comparison
- [ ] LLM-as-judge for answer faithfulness, validated against hand labels
- [ ] Langfuse/LangSmith tracing dashboards with cost per conversation
- [ ] Simulated-user multi-turn evals
- [ ] Rate limiting + spend cap; deploy to AWS/Azure with a public demo
- [ ] Reranker (cross-encoder) after RRF fusion
