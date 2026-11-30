"""Business tools the agent can call. Each carries a risk rating that decides whether a human
must approve it (see OpenAI's "A practical guide to building agents" on tool risk tiers)."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from pathlib import Path

RETURN_WINDOW_DAYS = 30


class Risk(str, Enum):
    LOW = "low"  # read-only
    HIGH = "high"  # moves money — gated by threshold + human approval


TOOL_RISK = {"lookup_order": Risk.LOW, "issue_refund": Risk.HIGH}


@dataclass
class Eligibility:
    eligible: bool
    reason: str
    policy_ids: list[str] = field(default_factory=list)  # policy sections that justify the decision


class OrderStore:
    def __init__(self, path: Path, today: Callable[[], date] = date.today):
        self._orders = {o["order_id"]: o for o in json.loads(path.read_text(encoding="utf-8"))}
        self.today = today
        self.refunds_issued: list[dict] = []

    def lookup_order(self, order_id: str) -> dict | None:
        order = self._orders.get(order_id.upper())
        return dict(order) if order else None

    def check_refund_eligibility(self, order: dict) -> Eligibility:
        if order["status"] in ("processing",):
            return Eligibility(
                True,
                "The order hasn't shipped yet, so it can be cancelled for a full refund.",
                ["refunds#cancelled-orders"],
            )
        if order["status"] != "delivered":
            return Eligibility(
                False,
                "This order has already shipped but isn't delivered yet. Once it arrives you can start a return.",
                ["refunds#cancelled-orders"],
            )
        if order.get("final_sale"):
            return Eligibility(False, "Items marked final sale can't be returned.", ["returns#non-returnable-items"])
        days = (self.today() - date.fromisoformat(order["delivered_on"])).days
        if days > RETURN_WINDOW_DAYS:
            return Eligibility(
                False,
                f"It was delivered {days} days ago, which is outside the {RETURN_WINDOW_DAYS}-day return window. "
                "It may still be covered by warranty.",
                ["returns#return-window", "warranty#warranty-coverage"],
            )
        return Eligibility(
            True,
            f"It was delivered {days} days ago, within the {RETURN_WINDOW_DAYS}-day return window.",
            ["returns#return-window"],
        )

    def issue_refund(self, order_id: str, amount: float, approved_by: str) -> dict:
        record = {
            "refund_id": f"RF-{len(self.refunds_issued) + 1:04d}",
            "order_id": order_id,
            "amount": amount,
            "approved_by": approved_by,
        }
        self.refunds_issued.append(record)
        return record
