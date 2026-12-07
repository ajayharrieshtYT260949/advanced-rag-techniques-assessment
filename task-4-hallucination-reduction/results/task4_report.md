# Task 4 – Hallucination Reduction

## Experiment setup

- Generation model: `qwen2.5:1.5b`
- Embedding model: `nomic-embed-text:latest`
- Retrieval: Task 1 hybrid retrieval using weighted reciprocal rank fusion
- Corpus: 60 chunks (12 original, 48 synthetic)
- Evaluation: 7 answerable and 3 unanswerable questions
- Retrieved context: top 3 chunks
- Temperature: 0
- Maximum generated tokens: 120

## Strategy comparison

| Metric | Baseline | Grounded | Strict |
|---|---:|---:|---:|
| Factually correct answers | 7 | 6 | 7 |
| Fact accuracy | 1.0 | 0.8571 | 1.0 |
| Citation-compliant answers | 3 | 2 | 1 |
| Citation compliance rate | 0.4286 | 0.2857 | 0.1429 |
| Combined correct answers | 3 | 2 | 1 |
| Combined answerable accuracy | 0.4286 | 0.2857 | 0.1429 |
| Correct refusals | 1 | 2 | 2 |
| Refusal accuracy | 0.3333 | 0.6667 | 0.6667 |
| Unanswerable non-refusal proxy | 2 | 1 | 1 |
| Low-score fallbacks | 0 | 0 | 0 |
| Average generation latency (ms) | 8753.71 | 6794.78 | 7124.23 |

## Metric definitions and limitations

- Fact accuracy checks required policy facts independently of citations.
- Citation compliance checks whether the expected source chunk ID is cited.
- Combined answerable correctness requires both the expected facts and the expected source citation.
- Refusal accuracy measures how many unanswerable questions received a detected refusal.
- The hallucination proxy counts non-refusal responses to unanswerable questions. It does not verify every claim in an answer.
- Low-score fallback is applied only by the strict strategy when the top RRF score is below the configured threshold.
- The RRF score is not a calibrated probability. The threshold is experimental.
- Refusal detection uses a phrase pattern and may miss semantically equivalent refusals.
- This is a small, deterministic evaluation set and does not establish general model reliability.

## Results

The detailed responses, retrieved chunks, scores, citations, and per-question assessments are stored in `task4_evaluation.json`.

## Conclusion

Compare answerable correctness and unanswerable refusal accuracy together. A strategy that refuses every question may avoid unsupported answers but is not useful. The preferred strategy should preserve supported answers while refusing unsupported policy details.
