import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "task-1-cross-encoder-reranking" / "results"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def test_benchmark_has_60_unique_chunks():
    chunks = load(DATA / "benchmark_chunks.json")
    ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(chunks) == 60
    assert len(set(ids)) == 60
    assert sum(not chunk["synthetic"] for chunk in chunks) == 12
    assert sum(chunk["synthetic"] for chunk in chunks) == 48


def test_original_evaluation_questions_are_preserved():
    questions = load(DATA / "evaluation_questions.json")
    chunks = load(DATA / "benchmark_chunks.json")
    chunk_ids = {chunk["chunk_id"] for chunk in chunks}

    assert len(questions) == 12
    assert all(q["expected_chunk_id"] in chunk_ids for q in questions)


def test_reranking_results_cover_all_questions():
    results = load(RESULTS / "reranking_results.json")

    assert len(results["evaluations"]) == 12
    assert results["quality"]["questions"] == 12
    assert results["quality"]["top_50_hit_at_5_before"] == 12
    assert results["quality"]["top_50_hit_at_5_after"] == 12
    assert results["quality"]["top_20_hit_at_5_before"] == 12
    assert results["quality"]["top_20_hit_at_5_after"] == 12


def test_rank_comparison_contains_expected_chunk():
    results = load(RESULTS / "reranking_results.json")

    for item in results["evaluations"]:
        assert item["top_50"]["rank_before"] is not None
        assert item["top_50"]["rank_after"] is not None
        assert item["top_20"]["rank_before"] is not None
        assert item["top_20"]["rank_after"] is not None


def test_top_20_is_faster_in_recorded_benchmark():
    results = load(RESULTS / "reranking_results.json")
    latency = results["latency_average_ms"]

    assert (
        latency["top_20"]["end_to_end_ms"]
        < latency["top_50"]["end_to_end_ms"]
    )
