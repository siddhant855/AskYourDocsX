# AskYourDocsX retrieval experiment

Split **dev** · 20 questions · 64 passages. Generation pending. Retrieval only.

Unanswerable queries are excluded from rank metrics. MRR is truncated at five. Times include any first use in this process.

| Mode | Scored | Recall@5 | MRR | nDCG@5 | p50 ms | p95 ms | Error rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 18 | 0.972 | 0.928 | 0.938 | 13.50 | 16.43 | 0.0% |
| bm25 | 18 | 0.944 | 0.889 | 0.903 | 0.10 | 0.16 | 0.0% |
| hybrid | 18 | 1.000 | 0.886 | 0.921 | 12.93 | 17.38 | 0.0% |
| rerank | 18 | 1.000 | 0.898 | 0.927 | 99.36 | 151.71 | 0.0% |

## Paired differences

Mean difference with percentile 95% interval over 5,000 paired resamples. At least 20 common scored questions are required. No adjustment for multiple comparisons.


See the manifest for environment and indexing costs. Generation proxies require human review. Blank CSV cells are unmeasured or inapplicable.
