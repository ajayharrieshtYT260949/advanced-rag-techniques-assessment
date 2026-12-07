# Task 3: Citation Validation

## Objective
Validate answer citations against known source chunk identifiers and detect missing or fabricated source references.

## Implementation
- Bracketed source citation extraction using a regular expression.
- Validation against available source chunk IDs.
- Detection of missing citations.
- Detection of fabricated or unknown source IDs.
- Support for multiple and duplicate citations.
- Optional citation requirement.
- Citation coverage calculation.

## Demonstration Results
- Total evaluation questions: 12
- Passed: 12
- Failed: 0
- Demonstration pass rate: 100.00%

## Question Results
| Question | Expected Source | Validated Sources | Result |
|---|---|---|---|
| Q01 | HR-014 | HR-014 | PASS |
| Q02 | HR-022 | HR-022 | PASS |
| Q03 | IT-008 | IT-008 | PASS |
| Q04 | FIN-031 | FIN-031 | PASS |
| Q05 | LEAVE-005 | LEAVE-005 | PASS |
| Q06 | SEC-019 | SEC-019 | PASS |
| Q07 | HR-014 | HR-014 | PASS |
| Q08 | HR-022 | HR-022 | PASS |
| Q09 | IT-012 | IT-012 | PASS |
| Q10 | FIN-031 | FIN-031 | PASS |
| Q11 | HR-011 | HR-011 | PASS |
| Q12 | IT-025 | IT-025 | PASS |

## Automated Test Coverage
- Valid citation acceptance.
- Missing citation rejection.
- Fabricated source ID rejection.
- Multiple valid citations.
- Mixed valid and invalid citations.
- Duplicate citation handling.
- Optional citation mode.
- Invalid input type handling.
- Empty source collection handling.

## Limitations
- The evaluation runner constructs source-grounded demonstration answers using the expected chunk ID. It does not measure independently generated LLM citations.
- The source dataset contains chunk IDs and text only.
- Document page numbers and original document references are unavailable, so page-level citation validation is not implemented.
- A valid source ID confirms that the cited chunk exists; it does not prove that the cited chunk supports every claim in the answer.

## Conclusion
The citation validator successfully demonstrates source-ID validation and detection of missing and unknown citations. Independent evaluation of generated-answer factual support remains future work.
