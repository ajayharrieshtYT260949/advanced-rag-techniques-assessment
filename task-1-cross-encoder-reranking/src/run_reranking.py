import json
import sys
import time
from pathlib import Path
from statistics import mean

from sentence_transformers import CrossEncoder

from retrieval import HybridRetriever


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "task-1-cross-encoder-reranking" / "results"

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def rerank(question, candidates, model):
    pairs = [(question, item["text"]) for item in candidates]
    scores = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    ranked = sorted(
        zip(candidates, scores),
        key=lambda pair: float(pair[1]),
        reverse=True
    )

    return [
        {
            **item,
            "cross_encoder_score": float(score),
            "rerank_rank": rank
        }
        for rank, (item, score) in enumerate(ranked, start=1)
    ]


def rank_of(results, expected_id, rank_key):
    for item in results:
        if item["chunk_id"] == expected_id:
            return item[rank_key]
    return None


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    chunks = json.loads(
        (DATA_DIR / "benchmark_chunks.json").read_text(encoding="utf-8-sig")
    )
    questions = json.loads(
        (DATA_DIR / "evaluation_questions.json").read_text(encoding="utf-8-sig")
    )

    print("========== INITIALIZE HYBRID RETRIEVER ==========")
    start = time.perf_counter()
    retriever = HybridRetriever(chunks)
    initialization_seconds = time.perf_counter() - start
    print(f"Retriever initialization: {initialization_seconds:.2f}s")

    print("\n========== LOAD CROSS-ENCODER ==========")
    start = time.perf_counter()
    model = CrossEncoder(CROSS_ENCODER_MODEL, device="cpu")
    model_load_seconds = time.perf_counter() - start
    print(f"Model load time: {model_load_seconds:.2f}s")

    # Warm up the model so first-use initialization does not distort timings.
    model.predict([("warm up", "warm up text")], show_progress_bar=False)

    evaluations = []
    timings = {
        "top_50": {"retrieval_ms": [], "reranking_ms": [], "end_to_end_ms": []},
        "top_20": {"retrieval_ms": [], "reranking_ms": [], "end_to_end_ms": []}
    }

    print("\n========== RUN EVALUATION ==========")

    for question in questions:
        qid = question["id"]
        query = question["question"]
        expected_id = question["expected_chunk_id"]

        # Top 50 candidate experiment
        start = time.perf_counter()
        candidates_50 = retriever.retrieve(query, candidate_count=50)
        retrieval_50_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        reranked_50 = rerank(query, candidates_50, model)
        reranking_50_ms = (time.perf_counter() - start) * 1000

        # Top 20 candidate experiment
        start = time.perf_counter()
        candidates_20 = retriever.retrieve(query, candidate_count=20)
        retrieval_20_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        reranked_20 = rerank(query, candidates_20, model)
        reranking_20_ms = (time.perf_counter() - start) * 1000

        before_50 = rank_of(candidates_50, expected_id, "hybrid_rank")
        after_50 = rank_of(reranked_50, expected_id, "rerank_rank")
        before_20 = rank_of(candidates_20, expected_id, "hybrid_rank")
        after_20 = rank_of(reranked_20, expected_id, "rerank_rank")

        timings["top_50"]["retrieval_ms"].append(retrieval_50_ms)
        timings["top_50"]["reranking_ms"].append(reranking_50_ms)
        timings["top_50"]["end_to_end_ms"].append(
            retrieval_50_ms + reranking_50_ms
        )

        timings["top_20"]["retrieval_ms"].append(retrieval_20_ms)
        timings["top_20"]["reranking_ms"].append(reranking_20_ms)
        timings["top_20"]["end_to_end_ms"].append(
            retrieval_20_ms + reranking_20_ms
        )

        evaluations.append({
            "question_id": qid,
            "question": query,
            "expected_chunk_id": expected_id,
            "top_50": {
                "candidate_count": len(candidates_50),
                "rank_before": before_50,
                "rank_after": after_50,
                "hit_at_5_before": before_50 is not None and before_50 <= 5,
                "hit_at_5_after": after_50 is not None and after_50 <= 5,
                "top_5": [
                    {
                        "chunk_id": item["chunk_id"],
                        "score": item["cross_encoder_score"]
                    }
                    for item in reranked_50[:5]
                ]
            },
            "top_20": {
                "candidate_count": len(candidates_20),
                "rank_before": before_20,
                "rank_after": after_20,
                "hit_at_5_before": before_20 is not None and before_20 <= 5,
                "hit_at_5_after": after_20 is not None and after_20 <= 5
            }
        })

        print(
            f"{qid} | {expected_id} | "
            f"Top50: {before_50} -> {after_50} | "
            f"Top20: {before_20} -> {after_20}"
        )

    def summarize(group):
        return {
            metric: round(mean(values), 2)
            for metric, values in group.items()
        }

    summary = {
        "corpus": {
            "total_chunks": len(chunks),
            "original_policy_chunks": sum(
                not item.get("synthetic", False) for item in chunks
            ),
            "synthetic_distractors": sum(
                item.get("synthetic", False) for item in chunks
            )
        },
        "models": {
            "embedding": "nomic-embed-text:latest",
            "cross_encoder": CROSS_ENCODER_MODEL
        },
        "initialization": {
            "retriever_seconds": round(initialization_seconds, 2),
            "cross_encoder_load_seconds": round(model_load_seconds, 2)
        },
        "latency_average_ms": {
            "top_50": summarize(timings["top_50"]),
            "top_20": summarize(timings["top_20"])
        },
        "quality": {
            "questions": len(evaluations),
            "top_50_hit_at_5_before": sum(
                e["top_50"]["hit_at_5_before"] for e in evaluations
            ),
            "top_50_hit_at_5_after": sum(
                e["top_50"]["hit_at_5_after"] for e in evaluations
            ),
            "top_20_hit_at_5_before": sum(
                e["top_20"]["hit_at_5_before"] for e in evaluations
            ),
            "top_20_hit_at_5_after": sum(
                e["top_20"]["hit_at_5_after"] for e in evaluations
            )
        },
        "evaluations": evaluations
    }

    output = RESULTS_DIR / "reranking_results.json"
    output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n========== AVERAGE LATENCY ==========")
    print(json.dumps(summary["latency_average_ms"], indent=2))

    print("\n========== HIT@5 ==========")
    print(json.dumps(summary["quality"], indent=2))

    print("\nResults saved:", output)


if __name__ == "__main__":
    main()
