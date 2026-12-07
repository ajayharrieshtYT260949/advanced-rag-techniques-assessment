import json
import re
from pathlib import Path

from metadata_filter import load_metadata, filter_metadata

ROOT = Path(__file__).resolve().parents[2]
CHUNKS_PATH = ROOT / "data" / "chunks.json"

SYNONYMS = {
    "leaving": {"resignation", "resign", "leaving"},
    "leave": {"resignation", "resign"},
    "resign": {"resignation", "notice"},
    "resignation": {"resign", "notice"},
    "warning": {"notice"},
    "advance": {"notice"},
    "organization": {"company", "employment"},
    "company": {"organization", "employment"},
    "days": {"period", "calendar"},
}

def tokenize(text):
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))

    expanded = set(tokens)

    for token in tokens:
        expanded.update(SYNONYMS.get(token, set()))

    return expanded

def search(
    query,
    top_k=5,
    department=None,
    doc_type=None,
    year=None,
    user_clearance="internal",
    metadata=None,
    chunks=None,
):
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    if chunks is None:
        chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8-sig"))

    if metadata is None:
        metadata = load_metadata()

    allowed = filter_metadata(
        metadata,
        department=department,
        doc_type=doc_type,
        year=year,
        user_clearance=user_clearance,
    )

    allowed_ids = {item["chunk_id"] for item in allowed}
    query_terms = tokenize(query)

    results = []

    for chunk in chunks:
        if chunk["chunk_id"] not in allowed_ids:
            continue

        terms = tokenize(chunk["text"])
        overlap = query_terms & terms

        if not overlap:
            continue

        score = len(overlap) / max(len(query_terms), 1)

        results.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "score": round(score, 4),
        })

    results.sort(key=lambda item: (-item["score"], item["chunk_id"]))
    return results[:top_k]
