# Reproducing and interpreting retrieval results

Run from the project root under Python 3.11 with the evaluation dependencies. The standard experiment fixes the input corpus, split, model revisions, token budget, recursive 500-character chunks, 100-character overlap, 20 candidates per branch, equal RRF weights, constant 60, rerank pool 15 and final five. Methods rotate in order by question. The first reranker call includes model startup. No generator is used unless explicitly requested.

```bash
python -m evaluation.evaluate --mode bm25 --retrieval-only
python -m evaluation.evaluate --mode all --split dev --retrieval-only
python -m evaluation.evaluate --mode all --preset lightweight --split dev --retrieval-only --output results/lightweight-dev
python -m evaluation.evaluate --mode all --split test --retrieval-only
```

For a fully disconnected run, prefetch the required weights and set `MODEL_DIR` as described in [deployment](deployment.md). BM25 with the default splitter needs no weights. The evaluation CLI fixes retrieval settings by preset and accepts `DEVICE` and `GROQ_MODEL` overrides. Use CPU and set `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1` and `TOKENIZERS_PARALLELISM=false` to approximate the recorded environment. Wall-clock results will vary.

To explicitly send synthetic questions and evidence to Groq, configure a server key and run `python -m evaluation.evaluate --mode all --split dev --generate --output results/generated-dev`. The command can incur inference charges and uses the same model, temperature and output limit across methods. Use `--output results/dev` to view it in the dashboard, replacing any previous local development report. The included runs remain separate. Do not point this command at private files. No live generation measurements are included.

## Metric definitions

For each answerable question, the ordered results are distinct source sections or table rows. Each of the 64 indexed passages maps to one label. The loader refuses to score a configuration that splits a labelled passage into multiple chunks. Precision@K divides the number of relevant hits by K even if fewer than K were returned. Recall@K divides by the number of required labels. Both are measured at 1, 3 and 5. Hit@5 records whether any label appears. Reciprocal rank is 1 divided by the first relevant position or zero if missing among five. Binary DCG@5 sums $1/\log_2(1+r)$ for each relevant rank $r$. nDCG divides by the ideal DCG with the same number of relevant labels.

Scores are macro averages across answerable questions with successful retrieval. Ambiguous questions require evidence for the alternatives. No-answer queries affect latency and error rates but are excluded from all rank scores. A failed generation can leave a valid retrieval score. Retrieval errors count toward failure rate. Review denominators before comparing. The paired bootstrap joins the two variants by question ID, samples question pairs with replacement 5,000 times using seed 42 and reports percentile 95% intervals for at least 20 pairs. Shared facts violate strict independence, so these are descriptive intervals.

## What happened on the test split

The [report](../benchmarks/runs/test/evaluation_report.md), [all measurements](../benchmarks/runs/test/comparison_summary.csv) and [failure list](../benchmarks/runs/test/failure_analysis.md) cover 320 searches across 80 test questions. Eight were intentionally unanswerable. All methods completed. The dense baseline is a controlled BGE configuration in the upgraded code. It does not measure the original internship app, which used MiniLM and three results.

| Method | P@1 | Recall@5 | MRR@5 | nDCG@5 | p50 / p95 ms |
|---|---:|---:|---:|---:|---:|
| dense | 0.875 | 0.942 | 0.921 | 0.906 | 28.29 / 36.73 |
| bm25 | 0.861 | 0.880 | 0.892 | 0.863 | 0.11 / 0.29 |
| hybrid | 0.847 | 0.949 | 0.904 | 0.902 | 28.33 / 37.92 |
| rerank | 0.861 | 0.951 | 0.914 | 0.904 | 186.96 / 244.97 |

Dense had the highest MRR and nDCG. Reranked hybrid had the largest measured recall, a difference of +0.009 versus dense with a paired interval of [−0.009, +0.035]. The data are compatible with a small loss or gain. Median time rose from 28.29 ms for dense to 186.96 ms with reranking. Standard hybrid remains a reasonable starting point when exact terms and semantic matches both matter. Prefer BM25 for a model-free lookup or dense for a simpler ranking pipeline. Compare on your own questions before enabling expensive reranking.

On the eight held-out paraphrases, dense recalled every labelled passage within five, while BM25 recalled half. Moving exact lexical matches up the fused list sometimes delayed the first relevant result. The [category breakdown](../benchmarks/runs/test/categories.csv) gives dense MRR 0.938 on paraphrases versus 0.671 for hybrid. For eight multi-hop cases, reranking achieved Recall@5 of 0.813 versus 0.729 for dense. Q074 retrieves a kit colour but often misses the depot record needed for the city. Q046 illustrates incomplete labels because several kit rows independently show the requested pairings. There is no post-test tuning or rescoring.

Shared indexing took 4.90 seconds, including about 1.04 seconds of passage encoding. Sampled peak server-process RSS during the indexing and query loop was about 702 MiB. This excludes subsequent plotting. A 50 ms sampler can miss brief peaks. Query latency covers search, scoring and any requested generation, excluding ingestion and UI rendering. The lightweight [development run](../benchmarks/runs/lightweight-dev/evaluation_report.md) used MiniLM, batches of eight and eight reranking candidates. Hybrid p50 was 12.93 ms versus 28.60 ms in [standard development](../benchmarks/runs/dev/evaluation_report.md), both at Recall@5 of 1.00 over only 18 answerable questions. Several settings changed together and runs occurred at different times. Peak RSS was higher in the lightweight run. No memory saving is claimed.

## Generation evidence and limitations

The optional runner scores reference-answer token-set F1, question-to-answer token-set F1 as a relevance proxy, selected-context precision and recall, fraction of cited references among the gold labels, and fraction of gold labels cited. The faithfulness proxy is the fraction of displayed claims passing the lexical and numeric check. Unsupported rate is its complement. No claims means no support score. Explicit abstentions or absence of context count as correct abstentions on unanswerable items only when there were no rejected lines. A rejected format is not credited as a successful refusal.

These diagnostics miss entailment, polarity, units, valid calculations, alternative evidence and synonyms. Citation coverage here measures gold-passage coverage, not the share of individual propositions with semantically adequate evidence. Inspect claims against sources and review numeric and ambiguous examples manually. No RAGAS or LLM judge was run. A judge could share the generator's blind spots and introduce cost, nondeterminism and a second external disclosure.

Usage comes from returned provider counts. Estimated USD requires both input and output counts and explicit per-million rates. Missing measurements stay blank. The CLI emits per-query JSONL, four metric and summary CSVs, a category CSV, run manifest, Markdown report, failure analysis and Plotly JSON specifications. Streamlit regenerates interactive charts from the CSV summaries. A chart specification can also be opened with `plotly.io.read_json(path).show()`. The retrieval experiment contains no evidence of generated answer quality.
