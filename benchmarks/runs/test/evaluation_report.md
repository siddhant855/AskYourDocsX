# AskYourDocsX retrieval experiment

Split **test** · 80 questions · 64 passages. Generation pending. Retrieval only.

Unanswerable queries are excluded from rank metrics. MRR is truncated at five. Times include any first use in this process.

| Mode | Scored | Recall@5 | MRR | nDCG@5 | p50 ms | p95 ms | Error rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 72 | 0.942 | 0.921 | 0.906 | 28.29 | 36.73 | 0.0% |
| bm25 | 72 | 0.880 | 0.892 | 0.863 | 0.11 | 0.29 | 0.0% |
| hybrid | 72 | 0.949 | 0.904 | 0.902 | 28.33 | 37.92 | 0.0% |
| rerank | 72 | 0.951 | 0.914 | 0.904 | 186.96 | 244.97 | 0.0% |

## Paired differences

Mean difference with percentile 95% interval over 5,000 paired resamples. At least 20 common scored questions are required. No adjustment for multiple comparisons.

- recall@5, dense minus bm25 (n=72) +0.062 [+0.007, +0.125]
- recall@5, hybrid minus bm25 (n=72) +0.069 [+0.021, +0.132]
- recall@5, hybrid minus dense (n=72) +0.007 [-0.014, +0.035]
- recall@5, rerank minus bm25 (n=72) +0.072 [+0.014, +0.134]
- recall@5, rerank minus dense (n=72) +0.009 [-0.009, +0.035]
- recall@5, rerank minus hybrid (n=72) +0.002 [-0.023, +0.028]
- mrr, dense minus bm25 (n=72) +0.029 [-0.035, +0.096]
- mrr, hybrid minus bm25 (n=72) +0.011 [-0.030, +0.052]
- mrr, hybrid minus dense (n=72) -0.018 [-0.061, +0.021]
- mrr, rerank minus bm25 (n=72) +0.021 [-0.034, +0.080]
- mrr, rerank minus dense (n=72) -0.008 [-0.050, +0.034]
- mrr, rerank minus hybrid (n=72) +0.010 [-0.019, +0.044]
- ndcg@5, dense minus bm25 (n=72) +0.043 [-0.015, +0.107]
- ndcg@5, hybrid minus bm25 (n=72) +0.039 [+0.003, +0.078]
- ndcg@5, hybrid minus dense (n=72) -0.004 [-0.039, +0.027]
- ndcg@5, rerank minus bm25 (n=72) +0.042 [-0.008, +0.097]
- ndcg@5, rerank minus dense (n=72) -0.002 [-0.034, +0.030]
- ndcg@5, rerank minus hybrid (n=72) +0.003 [-0.024, +0.032]

See the manifest for environment and indexing costs. Generation proxies require human review. Blank CSV cells are unmeasured or inapplicable.
