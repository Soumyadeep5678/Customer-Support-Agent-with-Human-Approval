from datetime import date

import pytest

from support_agent.agent import SupportAgent
from support_agent.config import Settings
from support_agent.llm import FakeBrain
from support_agent.retrieval import build_retriever
from support_agent.tools import OrderStore

TODAY = date(2026, 11, 30)


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, llm_provider="fake", database_url="", refund_approval_threshold=1000)


@pytest.fixture
def retriever(settings):
    return build_retriever(settings)


@pytest.fixture
def orders(settings) -> OrderStore:
    return OrderStore(settings.data_dir / "orders.json", today=lambda: TODAY)


@pytest.fixture
def agent(settings, retriever, orders) -> SupportAgent:
    return SupportAgent(settings=settings, brain=FakeBrain(), retriever=retriever, orders=orders)
