# Task 2: Metadata Filtering Evaluation

## Objective
Implement metadata-aware retrieval with department, document type, year, confidentiality, access-clearance, and outdated-document filters.

## Implementation
- Metadata records associated with the policy chunks.
- Department and document-type filtering.
- Optional publication-year filtering.
- Confidentiality classification and user-clearance enforcement.
- Exclusion of outdated documents by default.
- Lexical retrieval with domain-specific synonym expansion.

## Evaluation Results
- Total questions: 12
- Hit@5: 12/12
- Hit rate: 100.00%

## Question Results
| Question | Expected Chunk | Retrieved Top 5 | Hit@5 |
|---|---|---|---|
| Q01 | HR-014 | HR-014, HR-022, FIN-014, FIN-031, HR-030 | PASS |
| Q02 | HR-022 | HR-022, FIN-014, FIN-031, HR-014, HR-030 | PASS |
| Q03 | IT-008 | IT-008, FIN-031, HR-006, HR-022, HR-030 | PASS |
| Q04 | FIN-031 | FIN-031, SEC-019, FIN-014, HR-006, HR-014 | PASS |
| Q05 | LEAVE-005 | LEAVE-005, HR-011, HR-022, FIN-031, HR-014 | PASS |
| Q06 | SEC-019 | SEC-019, FIN-031, FIN-014, HR-014, HR-022 | PASS |
| Q07 | HR-014 | HR-014, HR-011, FIN-031, IT-012, FIN-014 | PASS |
| Q08 | HR-022 | HR-030, LEAVE-005, HR-022, IT-025, FIN-014 | PASS |
| Q09 | IT-012 | HR-014, IT-012, FIN-014, HR-011, HR-022 | PASS |
| Q10 | FIN-031 | FIN-031, IT-025, FIN-014, HR-006, HR-022 | PASS |
| Q11 | HR-011 | HR-011, LEAVE-005, FIN-014, FIN-031, HR-006 | PASS |
| Q12 | IT-025 | FIN-014, HR-014, IT-012, IT-025, HR-006 | PASS |

## Metadata Assumptions and Limitations
- Department is inferred from the policy identifier prefix.
- The internal confidentiality classification is an assessment assumption, not a verified source-document classification.
- Publication year is unknown where it is not present in the source data.
- Document status is unknown unless explicitly supplied.
- Retrieval currently uses token overlap and a domain-specific synonym dictionary; it is not embedding-based semantic retrieval.
- The evaluation score measures whether the expected chunk appears in the top five, not whether the first result is always correct.

## Conclusion
Metadata filtering and retrieval achieved 12/12 Hit@5 on the evaluation questions. All reported results are taken from the generated evaluation JSON.
