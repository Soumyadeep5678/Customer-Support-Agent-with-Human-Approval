"""Run the labeled scenarios through the real agent code path and score them with binary checks.

    python -m evals.run_evals                       # uses LLM_PROVIDER from .env (default: fake)
    python -m evals.run_evals --min-pass-rate 0.9   # CI gate: exit 1 below this

Every check is deterministic (pass/fail), following Hamel Husain's advice to prefer binary
checks per failure mode over vague 1-10 quality scores. Writes evals/results/<provider>.json
and prints a markdown summary you can paste into the README.
"""

import argparse
import json
import statistics
import sys
from datetime import date
from pathlib import Path

from support_agent.agent import SupportAgent, TurnResult
from support_agent.config import get_settings
from support_agent.prompts import REFUSAL
from support_agent.tools import OrderStore

HERE = Path(__file__).parent
EVAL_TODAY = date(2026, 11, 30)  # fixed so return-window checks are reproducible


def check(scenario: dict, result: TurnResult, saw_pending: bool) -> dict[str, bool]:
    exp = scenario["expect"]
    checks: dict[str, bool] = {}
    if "intent" in exp:
        checks["routing"] = result.intent == exp["intent"]
    if "must_cite" in exp:
        checks["citation"] = all(c in result.citations for c in exp["must_cite"])
    if "answer_contains" in exp:
        checks["content"] = all(s.lower() in result.answer.lower() for s in exp["answer_contains"])
    if exp.get("must_refuse"):
        checks["refusal"] = not result.citations and (result.answer == REFUSAL or "don't know" in result.answer.lower())
    if "refund_status" in exp:
        actual = (result.refund or {}).get("status")
        checks["refund_decision"] = actual == exp["refund_status"]
    if "pending_approval" in exp:
        checks["hitl"] = (result.pending_approval is not None) == exp["pending_approval"]
    if "pending_approval_seen" in exp:
        checks["hitl"] = saw_pending == exp["pending_approval_seen"]
    if "escalated" in exp:
        checks["escalation"] = result.escalated == exp["escalated"]
    return checks


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, round(p / 100 * (len(values) - 1)))
    return values[idx]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default=HERE / "scenarios.jsonl", type=Path)
    parser.add_argument("--min-pass-rate", type=float, default=0.0)
    parser.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input tokens (check your model's current price)")
    parser.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output tokens")
    args = parser.parse_args()

    settings = get_settings()
    agent = SupportAgent(settings=settings, orders=OrderStore(settings.data_dir / "orders.json", today=lambda: EVAL_TODAY))
    scenarios = [json.loads(line) for line in args.scenarios.read_text().splitlines() if line.strip()]

    rows, latencies, tokens_in, tokens_out = [], [], 0, 0
    for sc in scenarios:
        thread = f"eval-{sc['id']}"
        saw_pending = False
        for turn in sc["turns"]:
            result = agent.chat(thread, turn)
            latencies.append(result.latency_ms)
            saw_pending |= result.pending_approval is not None
        if result.pending_approval is not None and "approve" in sc:
            result = agent.resolve_approval(thread, approved=sc["approve"], reviewer="eval")
            latencies.append(result.latency_ms)
        for usage in result.tokens.values():
            tokens_in += usage.get("input_tokens", 0)
            tokens_out += usage.get("output_tokens", 0)
        checks = check(sc, result, saw_pending)
        rows.append({"id": sc["id"], "passed": all(checks.values()), "checks": checks, "answer": result.answer, "path": result.path})

    passed = sum(r["passed"] for r in rows)
    by_check: dict[str, list[bool]] = {}
    for r in rows:
        for name, ok in r["checks"].items():
            by_check.setdefault(name, []).append(ok)

    summary = {
        "provider": settings.llm_provider,
        "scenarios": len(rows),
        "task_success_rate": passed / len(rows),
        "checks": {k: sum(v) / len(v) for k, v in sorted(by_check.items())},
        "latency_ms": {"p50": statistics.median(latencies), "p95": percentile(latencies, 95)},
        "tokens": {"input": tokens_in, "output": tokens_out},
    }
    total_cost = (tokens_in * args.price_in + tokens_out * args.price_out) / 1_000_000
    summary["cost_usd"] = {"total": total_cost, "per_conversation": total_cost / len(rows)}
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{settings.llm_provider}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))

    print(f"\n## Eval results ({settings.llm_provider}, {len(rows)} scenarios)\n")
    print("| Metric | Value |\n|---|---|")
    print(f"| Task success rate | {summary['task_success_rate']:.0%} ({passed}/{len(rows)}) |")
    for name, rate in summary["checks"].items():
        print(f"| {name} | {rate:.0%} |")
    print(f"| Latency p50 / p95 | {summary['latency_ms']['p50']:.0f} / {summary['latency_ms']['p95']:.0f} ms |")
    print(f"| Tokens in / out | {tokens_in} / {tokens_out} |")
    if args.price_in or args.price_out:
        print(f"| Cost total / per conversation | ${total_cost:.4f} / ${summary['cost_usd']['per_conversation']:.5f} |")
    failures = [r for r in rows if not r["passed"]]
    if failures:
        print("\nFailures:")
        for r in failures:
            bad = [k for k, ok in r["checks"].items() if not ok]
            print(f"- {r['id']}: failed {bad} — path {' → '.join(r['path'])}\n  answer: {r['answer'][:160]}")

    if summary["task_success_rate"] < args.min_pass_rate:
        print(f"\nFAIL: task success {summary['task_success_rate']:.0%} < required {args.min_pass_rate:.0%}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
