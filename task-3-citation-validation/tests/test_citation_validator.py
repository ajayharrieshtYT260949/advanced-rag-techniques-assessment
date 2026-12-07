import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "task-3-citation-validation" / "src"))

from citation_validator import validate_citations


SOURCES = [
    {"chunk_id": "HR-014", "text": "Remote work policy"},
    {"chunk_id": "IT-008", "text": "Password security policy"},
]


def test_valid_citation():
    result = validate_citations(
        "Employees may work remotely [HR-014].",
        SOURCES,
    )
    assert result["is_valid"] is True
    assert result["valid_citations"] == ["HR-014"]


def test_missing_citation():
    result = validate_citations(
        "Employees may work remotely.",
        SOURCES,
    )
    assert result["is_valid"] is False
    assert result["missing_citation"] is True


def test_fabricated_source_id():
    result = validate_citations(
        "Employees may work remotely [HR-999].",
        SOURCES,
    )
    assert result["is_valid"] is False
    assert result["invalid_citations"] == ["HR-999"]


def test_multiple_valid_citations():
    result = validate_citations(
        "Remote work [HR-014] and passwords [IT-008].",
        SOURCES,
    )
    assert result["is_valid"] is True
    assert len(result["valid_citations"]) == 2


def test_mixed_valid_and_invalid_citations():
    result = validate_citations(
        "Remote work [HR-014] and another policy [HR-999].",
        SOURCES,
    )
    assert result["is_valid"] is False
    assert result["valid_citations"] == ["HR-014"]
    assert result["invalid_citations"] == ["HR-999"]


def test_duplicate_citations():
    result = validate_citations(
        "Remote work [HR-014] is allowed [HR-014].",
        SOURCES,
    )
    assert result["is_valid"] is True
    assert result["citation_count"] == 2
    assert result["cited_source_ids"] == ["HR-014"]


def test_citation_optional():
    result = validate_citations(
        "General information without a citation.",
        SOURCES,
        require_citation=False,
    )
    assert result["is_valid"] is True
    assert result["missing_citation"] is False


def test_invalid_input_type():
    try:
        validate_citations(None, SOURCES)
    except TypeError:
        return
    assert False, "Expected TypeError"


def test_empty_source_list():
    result = validate_citations(
        "Policy reference [HR-014].",
        [],
    )
    assert result["is_valid"] is False
    assert result["invalid_citations"] == ["HR-014"]
