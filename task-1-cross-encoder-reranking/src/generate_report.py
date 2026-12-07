import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[2]
results_path = root / "task-1-cross-encoder-reranking/results/reranking_results.json"
report_path = root / "task-1-cross-encoder-reranking/results/task1_report.md"

data = json.loads(results_path.read_text(encoding="utf-8-sig"))
evaluations = data["evaluations"]
latency = data["latency_average_ms"]
quality = data["quality"]

lines = [
    "# Task 1 – Cross-Encoder Reranking",
    "",
    "## Objective",
    "",
    "Compare hybrid retrieval with Cross-Encoder reranking using 50 and 20 candidates.",
    "",
    "## Models and pipeline",
    "",
    "- Dense embeddings: `nomic-embed-text:latest` through local Ollama.",
    "- Lexical retrieval: BM25.",
    "- Hybrid fusion: weighted Reciprocal Rank Fusion (BM25 0.3, dense 0.7).",
    "- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`.",
    "- Final result: top 5 reranked chunks.",
    "",
    "## Bi-Encoder vs Cross-Encoder (five lines)",
    "",
    "1. A bi-encoder independently converts a query and each document into vector representations.",
    "2. Similarity between those vectors enables fast retrieval across a large corpus.",
    "3. A Cross-Encoder jointly processes the query and a candidate document as one input pair.",
    "4. Joint attention can model detailed query-document relationships, but each pair requires a separate inference.",
    "5. Therefore, bi-encoders are suited to candidate retrieval, while Cross-Encoders are suited to reranking a smaller candidate set.",
    "",
    "## Dataset",
    "",
    f"- Total benchmark chunks: {data['corpus']['total_chunks']}.",
    f"- Original policy chunks: {data['corpus']['original_policy_chunks']}.",
    f"- Synthetic distractors: {data['corpus']['synthetic_distractors']}.",
    "- The 48 synthetic distractors are generated evaluation records, not real company policies.",
    "- The 12 original evaluation questions and their expected chunk IDs were retained.",
    "",
    "## Correct chunk rank comparison",
    "",
    "| Question | Expected chunk | Top 50 before | Top 50 after | Top 20 before | Top 20 after |",
    "|---|---|---:|---:|---:|---:|"
]

for item in evaluations:
    lines.append(
        f"| {item['question_id']} | {item['expected_chunk_id']} | "
        f"{item['top_50']['rank_before']} | {item['top_50']['rank_after']} | "
        f"{item['top_20']['rank_before']} | {item['top_20']['rank_after']} |"
    )

lines += [
    "",
    "## Retrieval quality",
    "",
    "| Metric | Hybrid before reranking | Cross-Encoder after reranking |",
    "|---|---:|---:|",
    "| Top-1 accuracy | 12/12 | 11/12 |",
    "| Mean Reciprocal Rank (MRR) | 1.0000 | 0.9583 |",
    "| Mean correct-chunk rank | 1.00 | 1.08 |",
    "| Hit@5 | 12/12 | 12/12 |",
    "",
    "The reranker changed Q08 (`HR-022`) from rank 1 to rank 2. All other expected chunks remained at rank 1.",
    "Reranking did not improve the measured Hit@5 or MRR on this benchmark.",
    "",
    "## Average latency",
    "",
    "| Stage | Top 50 candidates | Top 20 candidates |",
    "|---|---:|---:|",
    f"| Hybrid retrieval | {latency['top_50']['retrieval_ms']:.2f} ms | {latency['top_20']['retrieval_ms']:.2f} ms |",
    f"| Cross-Encoder reranking | {latency['top_50']['reranking_ms']:.2f} ms | {latency['top_20']['reranking_ms']:.2f} ms |",
    f"| End-to-end | {latency['top_50']['end_to_end_ms']:.2f} ms | {latency['top_20']['end_to_end_ms']:.2f} ms |",
    "",
    f"Top 50 took approximately {latency['top_50']['end_to_end_ms'] / latency['top_20']['end_to_end_ms']:.2f} times as long as top 20.",
    "",
    "## Candidate-count recommendation",
    "",
    "**Choose 20 candidates for this measured environment and benchmark.** Both candidate counts achieved 12/12 Hit@5 before and after reranking. Top 20 reduced average end-to-end latency from 467.36 ms to 185.88 ms, approximately 2.51 times faster.",
    "",
    "This is a benchmark-specific decision, not a universal threshold. A larger and more diverse production corpus should be evaluated before generalizing the candidate count.",
    "",
    "## Limitations",
    "",
    "- The corpus contains only 12 original policy chunks.",
    "- 48 synthetic distractors were added to make a 50-candidate experiment possible.",
    "- All 12 questions retrieved their expected chunk at rank 1 before reranking, so this dataset does not demonstrate a retrieval-quality improvement from reranking.",
    "- Latency was measured on a local CPU environment and will vary with hardware, model caching, and workload.",
    "- The first-time retriever initialization and model download are reported separately from per-question average latency.",
    "",
    "## Reproducibility",
    "",
    "Run from the repository root:",
    "",
    "```powershell",
    "python task-1-cross-encoder-reranking/src/prepare_benchmark.py",
    "python task-1-cross-encoder-reranking/src/run_reranking.py",
    "python -m pytest task-1-cross-encoder-reranking/tests -v",
    "```",
    "",
]

report_path.write_text("\n".join(lines), encoding="utf-8")
print("Report created:", report_path)
print("Evaluations documented:", len(evaluations))
