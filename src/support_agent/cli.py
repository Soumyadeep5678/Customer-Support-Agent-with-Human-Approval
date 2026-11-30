"""Interactive terminal chat: `python -m support_agent.cli`.

When a refund needs approval, you play the support specialist and approve or deny it.
"""

import uuid

from support_agent.agent import SupportAgent


def main() -> None:
    agent = SupportAgent()
    thread_id = uuid.uuid4().hex[:8]
    print(f"Kestrel Electronics support (provider: {agent.settings.llm_provider}, thread {thread_id})")
    print("Try: 'How long do refunds take?', 'Where is ORD-1003?', 'I want a refund for ORD-1001'. Ctrl+C to quit.\n")
    while True:
        try:
            message = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not message:
            continue
        result = agent.chat(thread_id, message)
        print(f"bot> {result.answer}")
        print(f"     [{result.intent} | {' → '.join(result.path)} | {result.latency_ms} ms]")
        if result.pending_approval:
            p = result.pending_approval
            decision = input(
                f"\n[specialist] Approve refund of {p['currency']} {p['amount']:.0f} for {p['order_id']}? [y/N] "
            )
            result = agent.resolve_approval(thread_id, decision.strip().lower() == "y", reviewer="cli-specialist")
            print(f"bot> {result.answer}\n")


if __name__ == "__main__":
    main()
