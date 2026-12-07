import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(__file__).resolve().parent

sys.path.insert(0, str(SRC))

from citation_validator import validate_citations


CHUNKS_PATH = ROOT / "data" / "chunks.json"
QUESTIONS_PATH = ROOT / "data" / "evaluation_questions.json"
RESULTS_DIR = ROOT / "task-3-citation-validation" / "results"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    chunks = load_json(CHUNKS_PATH)
    questions = load_json(QUESTIONS_PATH)

    chunk_by_id = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    results = []

    for question in questions:
        expected_id = question["expected_chunk_id"]

        # Construct a source-grounded demonstration answer using
        # the expected source chunk and its explicit citation.
        source_text = chunk_by_id[expected_id]["text"]
        answer = f"According to the policy: {source_text} [{expected_id}]"

        validation = validate_citations(answer, chunks)

        passed = (
            validation["is_valid"]
            and expected_id in validation["valid_citations"]
            and not validation["invalid_citations"]
        )

        results.append({
            "question_id": question["id"],
            "question": question["question"],
            "expected_source_id": expected_id,
            "answer": answer,
            "validation": validation,
            "passed": passed,
        })

    total = len(results)
    passed_count = sum(item["passed"] for item in results)

    report = {
        "total_questions": total,
        "passed": passed_count,
        "failed": total - passed_count,
        "citation_validation_rate": (
            passed_count / total if total else 0.0
        ),
        "results": results,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_DIR / "citation_evaluation.json"
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nTASK 3: CITATION VALIDATION")
    print("=" * 65)
    print(f"Questions: {total}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {total - passed_count}")
    print(f"Validation rate: {report['citation_validation_rate']:.4f}")

    for item in results:
        status = "PASS" if item["passed"] else "FAIL"
        print(
            f"{item['question_id']} {status} "
            f"Expected: {item['expected_source_id']} "
            f"Cited: {item['validation']['cited_source_ids']}"
        )

    print(f"\nResults saved: {output_path}")


if __name__ == "__main__":
    main()
