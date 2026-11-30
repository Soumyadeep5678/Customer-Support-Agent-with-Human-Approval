"""LLM access behind a small `Brain` interface.

Every LLM decision the graph makes goes through `Brain`, so the agent can run against
- `LLMBrain`: OpenAI / Azure OpenAI chat models with structured output, or
- `FakeBrain`: deterministic heuristics, used for unit tests, CI and keyless demos.
"""

import hashlib
import re
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from support_agent import prompts
from support_agent.config import Settings
from support_agent.retrieval.documents import Chunk, tokenize

Intent = Literal["policy", "order_status", "refund", "escalate", "smalltalk"]
ORDER_ID_RE = re.compile(r"\bORD-\d{4}\b", re.I)
CITATION_RE = re.compile(r"\[([a-z0-9-]+#[a-z0-9-]+)\]")


def extract_order_id(text: str) -> str | None:
    m = ORDER_ID_RE.search(text)
    return m.group(0).upper() if m else None


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)


class Brain(Protocol):
    def classify(self, question: str) -> Intent: ...

    def filter_relevant(self, question: str, chunks: list[Chunk]) -> list[Chunk]: ...

    def rewrite(self, question: str) -> str: ...

    def answer(self, question: str, chunks: list[Chunk]) -> Answer: ...


# --------------------------------------------------------------------------- real LLM


class Route(BaseModel):
    intent: Intent = Field(description="Which workflow should handle the customer's message")


class Relevance(BaseModel):
    relevant_ids: list[str] = Field(
        description="IDs of the passages that contain information needed to answer the question"
    )


class Rewrite(BaseModel):
    query: str = Field(description="A search query rewritten for a policy knowledge base")


class LLMBrain:
    def __init__(self, model: BaseChatModel):
        self.model = model

    def classify(self, question: str) -> Intent:
        result = self.model.with_structured_output(Route).invoke(
            [("system", prompts.ROUTER), ("human", question)]
        )
        return result.intent

    def filter_relevant(self, question: str, chunks: list[Chunk]) -> list[Chunk]:
        if not chunks:
            return []
        result = self.model.with_structured_output(Relevance).invoke(
            [
                ("system", prompts.GRADER),
                ("human", f"Question: {question}\n\nPassages:\n{prompts.format_context(chunks)}"),
            ]
        )
        keep = set(result.relevant_ids)
        return [c for c in chunks if c.id in keep]

    def rewrite(self, question: str) -> str:
        result = self.model.with_structured_output(Rewrite).invoke(
            [("system", prompts.REWRITER), ("human", question)]
        )
        return result.query

    def answer(self, question: str, chunks: list[Chunk]) -> Answer:
        msg = self.model.invoke(
            [
                ("system", prompts.ANSWER),
                ("human", f"Context:\n{prompts.format_context(chunks)}\n\nQuestion: {question}"),
            ]
        )
        text = str(msg.content)
        valid = {c.id for c in chunks}
        citations = [c for c in dict.fromkeys(CITATION_RE.findall(text)) if c in valid]
        return Answer(text=text, citations=citations)


# --------------------------------------------------------------------------- offline fake

REFUND_WORDS = ("refund", "money back", "return my", "return the", "return this", "send back")
STATUS_WORDS = ("where", "status", "track", "arrive", "shipped", "deliver")
ESCALATE_WORDS = ("human", "real person", "manager", "speak to", "talk to", "complaint", "supervisor")
SMALLTALK = {"hi", "hello", "hey", "thanks", "thank", "ok", "bye", "good", "morning"}
POLICY_QUESTION_WORDS = ("how long", "how many", "how do", "how does", "policy", "can i", "what", "when", "is it")
SYNONYMS = {
    "money back": "refund",
    "send back": "return",
    "broken": "defect warranty claim",
    "faulty": "defect warranty claim",
    "stopped working": "defect warranty claim",
    "delivery": "shipping delivery",
    "parcel": "shipping parcel",
    "cost": "charge",
}


class FakeBrain:
    """Keyword heuristics standing in for an LLM. Deterministic by design."""

    def classify(self, question: str) -> Intent:
        q = question.lower()
        words = set(re.findall(r"[a-z]+", q))
        has_order = extract_order_id(question) is not None
        if any(w in q for w in ESCALATE_WORDS):
            return "escalate"
        if any(w in q for w in REFUND_WORDS):
            if has_order or not any(q.startswith(p) or f" {p}" in q for p in POLICY_QUESTION_WORDS):
                return "refund"
            return "policy"
        if has_order and any(w in q for w in STATUS_WORDS):
            return "order_status"
        if words and words <= SMALLTALK:
            return "smalltalk"
        return "policy"

    def filter_relevant(self, question: str, chunks: list[Chunk]) -> list[Chunk]:
        q_tokens = set(tokenize(question))
        if not q_tokens:
            return []
        keep = []
        for c in chunks:
            overlap = len(q_tokens & set(tokenize(c.content)))
            if overlap >= 2 or overlap / len(q_tokens) >= 0.5:
                keep.append(c)
        return keep

    def rewrite(self, question: str) -> str:
        q = question.lower()
        for phrase, replacement in SYNONYMS.items():
            if phrase in q:
                q = f"{q} {replacement}"
        return q

    def answer(self, question: str, chunks: list[Chunk]) -> Answer:
        q_tokens = set(tokenize(question))
        scored: list[tuple[int, int, str, str]] = []
        for ci, c in enumerate(chunks):
            for sentence in re.split(r"(?<=[.!?])\s+", c.text):
                overlap = len(q_tokens & set(tokenize(sentence)))
                if overlap:
                    scored.append((overlap, -ci, sentence, c.id))
        best = sorted(scored, reverse=True)[:2]
        if not best:
            return Answer(text=prompts.REFUSAL)
        citations = list(dict.fromkeys(cid for *_, cid in best))
        body = " ".join(s for _, _, s, _ in best)
        return Answer(text=f"{body} " + " ".join(f"[{c}]" for c in citations), citations=citations)


class HashingEmbeddings(Embeddings):
    """Bag-of-words hashing embeddings: offline, deterministic, good enough for tests."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim)
        for tok in tokenize(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


# --------------------------------------------------------------------------- factories


def get_chat_model(settings: Settings) -> BaseChatModel:
    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=settings.openai_model, temperature=0, api_key=settings.openai_api_key)
    if settings.llm_provider == "azure":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_deployment=settings.azure_openai_chat_deployment,
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            temperature=0,
        )
    raise ValueError(f"No chat model for provider {settings.llm_provider!r}")


def get_brain(settings: Settings) -> Brain:
    if settings.llm_provider == "fake":
        return FakeBrain()
    return LLMBrain(get_chat_model(settings))


def get_embeddings(settings: Settings) -> Embeddings:
    if settings.llm_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=settings.openai_api_key)
    if settings.llm_provider == "azure":
        from langchain_openai import AzureOpenAIEmbeddings

        return AzureOpenAIEmbeddings(
            azure_deployment=settings.azure_openai_embedding_deployment,
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
        )
    return HashingEmbeddings()
