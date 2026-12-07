from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
METADATA_PATH = ROOT / "task-2-metadata-filtering" / "data" / "metadata.json"

def load_metadata(path=METADATA_PATH):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def normalize(value):
    return str(value).strip().lower()

def filter_metadata(
    records,
    department=None,
    doc_type=None,
    year=None,
    confidentiality=None,
    user_clearance="internal",
    exclude_outdated=True,
):
    levels = {
        "public": 0,
        "internal": 1,
        "confidential": 2,
        "restricted": 3,
    }

    if user_clearance not in levels:
        raise ValueError("Invalid user clearance")

    if confidentiality is not None and confidentiality not in levels:
        raise ValueError("Invalid confidentiality filter")

    results = []

    for record in records:
        if department and normalize(record.get("department")) != normalize(department):
            continue

        if doc_type and normalize(record.get("doc_type")) != normalize(doc_type):
            continue

        if year is not None and record.get("year") != year:
            continue

        if exclude_outdated and record.get("status") == "outdated":
            continue

        classification = record.get("confidentiality")

        if classification not in levels:
            continue

        # Enforce access control independently of requested filters.
        if levels[classification] > levels[user_clearance]:
            continue

        if confidentiality is not None:
            if levels[classification] < levels[confidentiality]:
                continue

        results.append(record)

    return results
