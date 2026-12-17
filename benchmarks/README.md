# Northwind and Linden benchmark

All nine documents in `documents/` are original fictional examples for this project. The two annual reports, two device manuals, staff policy, university rules, field study and two CSV registers contain 64 independently labelled sections or rows. The cases describe fictional organisations and procedures. Do not treat them as real advice.

Only the filenames in `evaluation.dataset.FILES` are ingested. The answer key, labels, generated reports and directory names never enter the index. Each question includes an ID, split, category, difficulty, expected answer, answerability, required document filenames, full supporting passages, source locations, grading guidance and a review flag. Page fields are null because the corpus consists of Markdown and CSV.

| Question family | Development | Test |
|---|---:|---:|
| Factual | 4 | 16 |
| Numerical | 3 | 12 |
| Multi-document | 3 | 12 |
| Table | 2 | 8 |
| Paraphrased | 2 | 8 |
| Multi-hop | 2 | 8 |
| Ambiguous | 2 | 8 |
| Unanswerable | 2 | 8 |
| Total | 20 | 80 |

Question IDs are disjoint. A deterministic sample within each family assigns one fifth to development. Both splits share the corpus and sometimes the same facts. This measures question generalisation on a known collection. It does not establish performance on unrelated organisations or new document layouts. Development is the only split for parameter experiments.

The test suite recomputes all 15 numerical reference quantities and verifies each recorded run against its source hashes and raw rankings. The loader checks ID and question uniqueness, document lists, labels and exact passage matches. It rejects a mismatch before scoring. Arithmetic, multi-hop completeness, ambiguity and absent evidence require human judgement. All 45 such cases are marked for review. Q046 also merits review because alternative kit rows support the manual-based reference. Q049 needs evidence linking a trial name to a coordinator. No independent human annotation or adjudication was performed. Keep the included scores attached to this version. Use a new version and a fresh holdout to assess revised relevance judgements.

The included `runs/` directories contain only measured synthetic experiments. Use `python -m evaluation.evaluate --mode all --retrieval-only` to create a new development result under `results/dev`. See [evaluation](../docs/evaluation.md).
