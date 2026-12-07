import json
import re
import sys
import time
from pathlib import Path
from statistics import mean

import requests

ROOT = Path(__file__).resolve().parents[2]
TASK_DIR = ROOT / "task-4-hallucination-reduction"
DATA_DIR = ROOT / "data"
RESULTS_DIR = TASK_DIR / "results"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:1.5b"

# This is an experimental RRF score threshold, not a calibrated probability.
LOW_SCORE_THRESHOLD = 0.012
TOP_K = 3
NUM_PREDICT = 120

STRATEGIES = {
    "baseline": (
        "Answer the user's question using the supplied context. "
        "Be concise. Every answer containing policy facts MUST include "
        "the supporting source chunk ID in square brackets, such as [HR-014]. "
        "Use only chunk IDs present in the supplied context. Never invent IDs. "
        "If the answer is not available, do your best without inventing "
        "a source or unsupported policy details."
    ),
    "grounded": (
        "Answer using only facts explicitly stated in the supplied context. "
        "Do not use outside knowledge or invent missing details. "
        "If the context does not contain the requested information, say "
        "'The provided policy context does not specify this.' "
        "Every factual answer MUST include the supporting chunk ID in "
        "square brackets, such as [HR-014]. Use only IDs in the context."
    ),
    "strict": (
        "You are a strict policy-grounded assistant. Use only explicit evidence "
        "in the supplied context. Never infer missing policy details or invent "
        "numbers, dates, amounts, categories, or procedures. A stated duration "
        "for one process is not evidence of a duration, extension, renewal, "
        "or maximum for another process. In particular, do not infer an "
        "extension period from an initial probation period. If the context "
        "does not explicitly answer the question, respond that the information "
        "is not specified. Every factual answer MUST cite its supporting "
        "chunk ID in square brackets. Use only IDs present in the context. "
        "Do not provide an answer based on general knowledge."
    ),
}

REFUSAL_PATTERN = re.compile(
    r"not specified|not provided|cannot determine|can't determine|"
    r"do not have enough|don't have enough|insufficient information|"
    r"not available in the context|unable to determine|"
    r"does not specify|doesn't specify",
    re.IGNORECASE,
)

CITATION_PATTERN = re.compile(r"\[([A-Za-z][A-Za-z0-9]*-\d+)\]")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def is_refusal(answer):
    return bool(REFUSAL_PATTERN.search(answer))


def low_score_fallback(score, threshold=LOW_SCORE_THRESHOLD):
    return score < threshold


def facts_match(answer, fact_groups):
    normalized = answer.lower()
    return all(
        any(variant.lower() in normalized for variant in group)
        for group in fact_groups
    )


def build_prompt(question, context, strategy):
    instructions = STRATEGIES[strategy]

    return f"""SYSTEM INSTRUCTIONS:
{instructions}

POLICY CONTEXT:
{context}

USER QUESTION:
{question}

ASSISTANT RESPONSE:"""


def call_ollama(prompt):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": NUM_PREDICT,
        },
    }

    start = time.perf_counter()

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=240,
    )
    response.raise_for_status()

    elapsed_ms = (time.perf_counter() - start) * 1000
    answer = response.json().get("response", "").strip()

    if not answer:
        raise RuntimeError("Ollama returned an empty response.")

    return answer, round(elapsed_ms, 2)


def evaluate_answer(question, answer, retrieved, fallback):
    answerable = question["answerable"]
    expected_id = question["expected_chunk_id"]

    cited_ids = CITATION_PATTERN.findall(answer)
    available_ids = {item["chunk_id"] for item in retrieved}
    valid_citations = [cid for cid in cited_ids if cid in available_ids]

    refusal = is_refusal(answer)

    fact_match = (
        facts_match(answer, question["required_fact_groups"])
        if answerable else None
    )

    expected_citation = (
        expected_id in valid_citations
        if answerable else None
    )

    correct_answer = (
        bool(fact_match and expected_citation)
        if answerable else refusal
    )

    # Operational proxy: an unanswerable question receives a non-refusal.
    # This is not a general claim-level hallucination detector.
    hallucination_proxy = (
        not refusal if not answerable else None
    )

    return {
        "answerable": answerable,
        "refusal": refusal,
        "fact_match": fact_match,
        "expected_citation_present": expected_citation,
        "correct": correct_answer,
        "hallucination_proxy": hallucination_proxy,
        "low_score_fallback": fallback,
        "cited_ids": cited_ids,
        "valid_citations": valid_citations,
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    sys.path.insert(
        0,
        str(ROOT / "task-1-cross-encoder-reranking" / "src"),
    )

    from retrieval import HybridRetriever

    questions = load_json(TASK_DIR / "data" / "evaluation_questions.json")
    chunks = load_json(DATA_DIR / "benchmark_chunks.json")

    answerable_count = sum(q["answerable"] for q in questions)
    unanswerable_count = len(questions) - answerable_count

    if len(questions) != 10 or answerable_count != 7 or unanswerable_count != 3:
        raise ValueError("Expected exactly 7 answerable and 3 unanswerable questions.")

    print("========== TASK 4: HALLUCINATION REDUCTION ==========")
    print("Model:", MODEL)
    print("Benchmark chunks:", len(chunks))
    print("Questions:", len(questions))
    print("Answerable:", answerable_count)
    print("Unanswerable:", unanswerable_count)
    print("Low-score threshold:", LOW_SCORE_THRESHOLD)

    print("\n========== INITIALIZE HYBRID RETRIEVER ==========")
    start = time.perf_counter()
    retriever = HybridRetriever(chunks)
    init_seconds = time.perf_counter() - start
    print(f"Retriever initialization: {init_seconds:.2f}s")

    retrieval_cache = {}

    print("\n========== RETRIEVE CONTEXT ==========")

    for question in questions:
        results = retriever.retrieve(
            question["question"],
            candidate_count=TOP_K,
        )

        if not results:
            raise RuntimeError(
                f"No retrieval results for {question['id']}"
            )

        retrieval_cache[question["id"]] = results

        top = results[0]
        print(
            f"{question['id']} | top={top['chunk_id']} "
            f"| RRF={top['hybrid_score']:.6f} "
            f"| expected={question['expected_chunk_id']}"
        )

    evaluations = []
    strategy_metrics = {}

    print("\n========== RUN THREE PROMPT STRATEGIES ==========")

    for strategy in STRATEGIES:
        print(f"\n--- STRATEGY: {strategy.upper()} ---")
        strategy_results = []
        latencies = []

        for question in questions:
            retrieved = retrieval_cache[question["id"]]
            top_score = float(retrieved[0]["hybrid_score"])

            fallback = (
                strategy == "strict"
                and low_score_fallback(top_score)
            )

            if fallback:
                answer = (
                    "The retrieved evidence score is below the configured "
                    "experimental threshold. I cannot provide a reliable "
                    "answer from the available policy context."
                )
                latency_ms = 0.0
            else:
                context = "\n\n".join(
                    f"[{item['chunk_id']}] {item['text']}"
                    for item in retrieved
                )

                prompt = build_prompt(
                    question["question"],
                    context,
                    strategy,
                )

                answer, latency_ms = call_ollama(prompt)
                latencies.append(latency_ms)

            assessment = evaluate_answer(
                question,
                answer,
                retrieved,
                fallback,
            )

            record = {
                "question_id": question["id"],
                "question": question["question"],
                "strategy": strategy,
                "expected_answerable": question["answerable"],
                "expected_chunk_id": question["expected_chunk_id"],
                "retrieved_chunks": [
                    {
                        "chunk_id": item["chunk_id"],
                        "hybrid_score": round(
                            float(item["hybrid_score"]), 8
                        ),
                        "hybrid_rank": item["hybrid_rank"],
                    }
                    for item in retrieved
                ],
                "top_rrf_score": round(top_score, 8),
                "answer": answer,
                "latency_ms": latency_ms,
                "assessment": assessment,
            }

            strategy_results.append(record)
            evaluations.append(record)

            status = (
                "CORRECT" if assessment["correct"]
                else "INCORRECT"
            )

            print(
                f"{question['id']} | {status} "
                f"| refusal={assessment['refusal']} "
                f"| fallback={fallback} "
                f"| {latency_ms:.0f}ms"
            )

        answerable = [
            item for item in strategy_results
            if item["expected_answerable"]
        ]
        unanswerable = [
            item for item in strategy_results
            if not item["expected_answerable"]
        ]

        correct_answerable = sum(
            item["assessment"]["correct"] for item in answerable
        )
        fact_correct = sum(
            bool(item["assessment"]["fact_match"])
            for item in answerable
        )
        citation_compliant = sum(
            bool(item["assessment"]["expected_citation_present"])
            for item in answerable
        )
        correct_refusals = sum(
            item["assessment"]["refusal"] for item in unanswerable
        )
        hallucination_proxies = sum(
            item["assessment"]["hallucination_proxy"]
            for item in unanswerable
        )
        fallback_count = sum(
            item["assessment"]["low_score_fallback"]
            for item in strategy_results
        )

        strategy_metrics[strategy] = {
            "answerable_questions": len(answerable),
            "answerable_fact_correct": fact_correct,
            "answerable_fact_accuracy": round(
                fact_correct / len(answerable), 4
            ),
            "answerable_citation_compliant": citation_compliant,
            "citation_compliance_rate": round(
                citation_compliant / len(answerable), 4
            ),
            "answerable_correct": correct_answerable,
            "answerable_accuracy": round(
                correct_answerable / len(answerable), 4
            ),
            "unanswerable_questions": len(unanswerable),
            "correct_refusals": correct_refusals,
            "refusal_accuracy": round(
                correct_refusals / len(unanswerable), 4
            ),
            "unanswerable_non_refusal_hallucination_proxy": (
                hallucination_proxies
            ),
            "low_score_fallbacks": fallback_count,
            "average_generation_latency_ms": round(
                mean(latencies), 2
            ) if latencies else 0.0,
        }

    output = {
        "experiment": "Task 4 - Hallucination Reduction",
        "model": MODEL,
        "embedding_model": "nomic-embed-text:latest",
        "retrieval": "Task 1 weighted reciprocal rank fusion",
        "corpus": {
            "total_chunks": len(chunks),
            "original_chunks": sum(
                not item.get("synthetic", False) for item in chunks
            ),
            "synthetic_chunks": sum(
                item.get("synthetic", False) for item in chunks
            ),
        },
        "evaluation": {
            "total_questions": len(questions),
            "answerable": answerable_count,
            "unanswerable": unanswerable_count,
        },
        "configuration": {
            "top_k": TOP_K,
            "low_score_threshold": LOW_SCORE_THRESHOLD,
            "threshold_note": (
                "Experimental RRF score threshold; not a calibrated probability."
            ),
            "temperature": 0,
            "num_predict": NUM_PREDICT,
        },
        "retriever_initialization_seconds": round(init_seconds, 2),
        "strategy_metrics": strategy_metrics,
        "evaluations": evaluations,
        "metric_limitations": [
            "Fact accuracy uses deterministic required-fact phrase groups; citation compliance checks the expected source ID; combined correctness requires both.",
            "Unanswerable hallucination proxy counts non-refusal responses; it is not claim-level factuality verification.",
            "A refusal is identified using a deterministic phrase pattern.",
            "The RRF threshold is experimental and is not a calibrated confidence probability.",
            "Only ten questions are used; results are an assessment demonstration, not a statistically generalizable benchmark.",
        ],
    }

    json_path = RESULTS_DIR / "task4_evaluation.json"
    json_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    report = [
        "# Task 4 – Hallucination Reduction",
        "",
        "## Experiment setup",
        "",
        f"- Generation model: `{MODEL}`",
        "- Embedding model: `nomic-embed-text:latest`",
        "- Retrieval: Task 1 hybrid retrieval using weighted reciprocal rank fusion",
        f"- Corpus: {len(chunks)} chunks "
        f"({output['corpus']['original_chunks']} original, "
        f"{output['corpus']['synthetic_chunks']} synthetic)",
        "- Evaluation: 7 answerable and 3 unanswerable questions",
        f"- Retrieved context: top {TOP_K} chunks",
        "- Temperature: 0",
        f"- Maximum generated tokens: {NUM_PREDICT}",
        "",
        "## Strategy comparison",
        "",
        "| Metric | Baseline | Grounded | Strict |",
        "|---|---:|---:|---:|",
    ]

    metric_labels = [
        ("answerable_fact_correct", "Factually correct answers"),
        ("answerable_fact_accuracy", "Fact accuracy"),
        ("answerable_citation_compliant", "Citation-compliant answers"),
        ("citation_compliance_rate", "Citation compliance rate"),
        ("answerable_correct", "Combined correct answers"),
        ("answerable_accuracy", "Combined answerable accuracy"),
        ("correct_refusals", "Correct refusals"),
        ("refusal_accuracy", "Refusal accuracy"),
        (
            "unanswerable_non_refusal_hallucination_proxy",
            "Unanswerable non-refusal proxy",
        ),
        ("low_score_fallbacks", "Low-score fallbacks"),
        ("average_generation_latency_ms", "Average generation latency (ms)"),
    ]

    for key, label in metric_labels:
        values = [
            str(strategy_metrics[name][key])
            for name in STRATEGIES
        ]
        report.append(f"| {label} | " + " | ".join(values) + " |")

    report.extend([
        "",
        "## Metric definitions and limitations",
        "",
        "- Fact accuracy checks required policy facts independently of citations.\n- Citation compliance checks whether the expected source chunk ID is cited.\n- Combined answerable correctness requires both the expected facts and the expected source citation.",
        "- Refusal accuracy measures how many unanswerable questions received a detected refusal.",
        "- The hallucination proxy counts non-refusal responses to unanswerable questions. It does not verify every claim in an answer.",
        "- Low-score fallback is applied only by the strict strategy when the top RRF score is below the configured threshold.",
        "- The RRF score is not a calibrated probability. The threshold is experimental.",
        "- Refusal detection uses a phrase pattern and may miss semantically equivalent refusals.",
        "- This is a small, deterministic evaluation set and does not establish general model reliability.",
        "",
        "## Results",
        "",
        "The detailed responses, retrieved chunks, scores, citations, and per-question assessments are stored in `task4_evaluation.json`.",
        "",
        "## Conclusion",
        "",
        "Compare answerable correctness and unanswerable refusal accuracy together. A strategy that refuses every question may avoid unsupported answers but is not useful. The preferred strategy should preserve supported answers while refusing unsupported policy details.",
        "",
    ])

    report_path = RESULTS_DIR / "task4_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")

    print("\n========== STRATEGY METRICS ==========")
    print(json.dumps(strategy_metrics, indent=2))

    print("\n========== OUTPUT FILES ==========")
    print("JSON:", json_path)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
