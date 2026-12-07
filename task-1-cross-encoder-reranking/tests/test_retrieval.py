import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from retrieval import cosine_similarity, find_rank, tokenize


def test_tokenize_normalizes_text():
    assert tokenize("Remote Work POLICY 10 AM") == [
        "remote", "work", "policy", "10", "am"
    ]


def test_cosine_similarity_returns_expected_order():
    query = [1.0, 0.0]
    matrix = [
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0]
    ]

    scores = cosine_similarity(query, matrix)

    assert np.argmax(scores) == 0
    assert np.isclose(scores[0], 1.0)
    assert np.isclose(scores[1], 0.0)
    assert np.isclose(scores[2], -1.0)


def test_find_rank_returns_matching_hybrid_rank():
    results = [
        {"chunk_id": "HR-014", "hybrid_rank": 1},
        {"chunk_id": "IT-008", "hybrid_rank": 2}
    ]

    assert find_rank(results, "IT-008") == 2


def test_find_rank_returns_none_when_missing():
    assert find_rank([], "UNKNOWN") is None
