import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metadata_filter import filter_metadata, load_metadata
from retrieval import search

def test_metadata_has_all_chunks():
    records = load_metadata()
    assert len(records) == 12
    assert len({r["chunk_id"] for r in records}) == 12

def test_department_filter():
    results = filter_metadata(load_metadata(), department="HR")
    assert results
    assert all(r["department"] == "HR" for r in results)

def test_finance_filter():
    results = filter_metadata(load_metadata(), department="Finance")
    assert {r["chunk_id"] for r in results} == {"FIN-031", "FIN-014"}

def test_document_type_filter():
    results = filter_metadata(load_metadata(), doc_type="policy")
    assert len(results) == 12

def test_year_filter():
    records = [
        {"chunk_id": "A", "department": "HR", "doc_type": "policy",
         "year": 2025, "confidentiality": "internal", "status": "active"},
        {"chunk_id": "B", "department": "HR", "doc_type": "policy",
         "year": 2026, "confidentiality": "internal", "status": "active"},
    ]
    results = filter_metadata(records, year=2025)
    assert [r["chunk_id"] for r in results] == ["A"]

def test_outdated_document_exclusion():
    records = [
        {"chunk_id": "A", "department": "HR", "doc_type": "policy",
         "year": 2025, "confidentiality": "internal", "status": "outdated"},
    ]
    assert filter_metadata(records) == []
    assert len(filter_metadata(records, exclude_outdated=False)) == 1

def test_confidentiality_enforcement():
    records = [
        {"chunk_id": "A", "department": "HR", "doc_type": "policy",
         "year": 2025, "confidentiality": "internal", "status": "active"},
        {"chunk_id": "B", "department": "HR", "doc_type": "policy",
         "year": 2025, "confidentiality": "confidential", "status": "active"},
        {"chunk_id": "C", "department": "HR", "doc_type": "policy",
         "year": 2025, "confidentiality": "restricted", "status": "active"},
    ]
    results = filter_metadata(records, user_clearance="internal")
    assert [r["chunk_id"] for r in results] == ["A"]

def test_restricted_user_can_access_internal():
    records = load_metadata()
    results = filter_metadata(records, user_clearance="restricted")
    assert len(results) == 12

def test_invalid_clearance_rejected():
    try:
        filter_metadata(load_metadata(), user_clearance="superuser")
    except ValueError:
        return
    assert False, "Invalid clearance should raise ValueError"

def test_search_respects_department():
    results = search("remote work policy", department="HR")
    assert results
    assert all(r["chunk_id"].startswith("HR-") for r in results)

def test_search_top_k():
    results = search("employee policy", top_k=2)
    assert len(results) <= 2

def test_invalid_top_k():
    try:
        search("policy", top_k=0)
    except ValueError:
        return
    assert False, "top_k=0 should fail"
