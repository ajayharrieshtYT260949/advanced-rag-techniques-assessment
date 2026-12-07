import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from retrieval import search
from metadata_filter import load_metadata

questions = json.loads(
    (ROOT / "data" / "evaluation_questions.json").read_text(encoding="utf-8-sig")
)

metadata = load_metadata()
results = []

for question in questions:
    hits = search(
        question["question"],
        top_k=5,
        metadata=metadata,
    )

    expected = question["expected_chunk_id"]
    retrieved = [hit["chunk_id"] for hit in hits]

    results.append({
        "question_id": question["id"],
        "question": question["question"],
        "expected_chunk_id": expected,
        "retrieved": retrieved,
        "hit_at_5": expected in retrieved,
    })

total = len(results)
hits = sum(item["hit_at_5"] for item in results)

report = {
    "total_questions": total,
    "hit_at_5": hits,
    "hit_rate_at_5": round(hits / total, 4) if total else 0,
    "results": results,
}

output = ROOT / "task-2-metadata-filtering" / "results" / "metadata_evaluation.json"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("Questions:", total)
print("Hit@5:", hits, "/", total)
print("Hit rate:", report["hit_rate_at_5"])

for item in results:
    print(
        item["question_id"],
        "PASS" if item["hit_at_5"] else "MISS",
        "Expected:", item["expected_chunk_id"],
        "Retrieved:", item["retrieved"][:3],
    )
