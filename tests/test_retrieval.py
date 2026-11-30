from support_agent.retrieval.documents import load_chunks
from support_agent.retrieval.hybrid import reciprocal_rank_fusion


def test_chunks_have_stable_citation_ids(settings):
    ids = {c.id for c in load_chunks(settings.data_dir / "policies")}
    assert {"returns#return-window", "refunds#refund-timeline", "warranty#warranty-coverage"} <= ids


def test_rrf_rewards_agreement_between_rankers():
    scores = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert scores["a"] == scores["b"] > scores["c"] == scores["d"]


def test_hybrid_search_finds_the_right_section(retriever):
    cases = {
        "How many days do I have to return an item?": "returns#return-window",
        "How long until my refund arrives with UPI?": "refunds#refund-timeline",
        "Is shipping free?": "shipping#shipping-charges",
        "Does the warranty cover liquid damage?": "warranty#what-the-warranty-does-not-cover",
    }
    for query, expected in cases.items():
        top = [h.chunk.id for h in retriever.search(query, k=3)]
        assert expected in top, (query, top)
