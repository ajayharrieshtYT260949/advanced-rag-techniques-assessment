import json
from pathlib import Path

data_dir = Path("data")

original = json.loads(
    (data_dir / "chunks.json").read_text(encoding="utf-8-sig")
)

# Synthetic distractors are deliberately unrelated to the 12 gold policies.
topics = [
    ("FAC", "Office Facilities", "Employees can request desk adjustments through the facilities portal. Requests are reviewed by the workplace team."),
    ("TRN", "Training Policy", "Employees may register for professional development workshops through the learning management system."),
    ("EVT", "Company Events", "The events team coordinates employee gatherings, internal celebrations, and quarterly town halls."),
    ("COM", "Internal Communications", "Company announcements are distributed through the internal communications platform."),
    ("PROC", "Procurement Policy", "Department heads submit purchase requests through the procurement workflow for review."),
    ("VIS", "Visitor Management", "Visitors must be registered by their host and follow the reception team's instructions."),
    ("PARK", "Parking Guidelines", "Employees may request parking access through workplace administration, subject to availability."),
    ("MEET", "Meeting Room Guidelines", "Meeting rooms should be reserved through the shared calendar and released when no longer required.")
]

distractors = []

for topic_index, (prefix, title, text) in enumerate(topics, start=1):
    for variant in range(1, 7):
        distractors.append({
            "chunk_id": f"SYN-{prefix}-{variant:02d}",
            "text": (
                f"{title} - Benchmark Sample {variant}. "
                f"{text} "
                f"This synthetic benchmark record is included for retrieval "
                f"evaluation and is not an authoritative company policy."
            ),
            "synthetic": True
        })

# Preserve the original records and identify them as authoritative source chunks.
benchmark = [
    {**chunk, "synthetic": False}
    for chunk in original
] + distractors

output = data_dir / "benchmark_chunks.json"
output.write_text(
    json.dumps(benchmark, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("========== BENCHMARK CORPUS ==========")
print("Original policy chunks:", len(original))
print("Synthetic distractors:", len(distractors))
print("Total chunks:", len(benchmark))
print("Unique chunk IDs:", len({c["chunk_id"] for c in benchmark}))
print("Synthetic records:", sum(c["synthetic"] for c in benchmark))
print("Saved:", output)
