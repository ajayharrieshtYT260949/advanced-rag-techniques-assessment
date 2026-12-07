import re


CITATION_PATTERN = re.compile(r"\[([A-Za-z][A-Za-z0-9]*-\d+)\]")


def validate_citations(answer, source_chunks, require_citation=True):
    """
    Validate bracketed chunk-ID citations against available source chunks.

    Example:
        The remote work policy allows three days per week [HR-014].
    """
    if not isinstance(answer, str):
        raise TypeError("answer must be a string")

    if not isinstance(source_chunks, list):
        raise TypeError("source_chunks must be a list")

    valid_source_ids = {
        item["chunk_id"]
        for item in source_chunks
        if isinstance(item, dict) and isinstance(item.get("chunk_id"), str)
    }

    cited_ids = CITATION_PATTERN.findall(answer)
    unique_cited_ids = list(dict.fromkeys(cited_ids))

    valid_citations = [
        source_id for source_id in unique_cited_ids
        if source_id in valid_source_ids
    ]

    invalid_citations = [
        source_id for source_id in unique_cited_ids
        if source_id not in valid_source_ids
    ]

    missing_citation = require_citation and len(cited_ids) == 0

    is_valid = (
        not missing_citation
        and len(invalid_citations) == 0
    )

    return {
        "is_valid": is_valid,
        "citation_count": len(cited_ids),
        "cited_source_ids": unique_cited_ids,
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "missing_citation": missing_citation,
        "citation_coverage": (
            len(valid_citations) / len(unique_cited_ids)
            if unique_cited_ids else 0.0
        ),
    }
