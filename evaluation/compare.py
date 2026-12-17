import json
from pathlib import Path

import pandas as pd
import plotly.express as px

from .metrics import GENERATION, RETRIEVAL, bootstrap


def figures(summary: pd.DataFrame):
    for name in ("recall", "precision"):
        df = summary.melt("mode", [f"{name}@{k}" for k in (1, 3, 5)], "k", "score")
        yield (
            name,
            px.line(
                df,
                x="k",
                y="score",
                color="mode",
                markers=True,
                title=name.title() + " at K",
                range_y=[0, 1.05],
            ),
        )
    for key in ("mrr", "ndcg@5", "p50_ms", "faithfulness_proxy", "citation_correctness"):
        if summary[key].notna().any():
            yield key, px.bar(summary, x="mode", y=key, color="mode", title=key)
    yield (
        "tradeoff",
        px.scatter(
            summary,
            x="p50_ms",
            y="recall@5",
            color="mode",
            log_x=True,
            title="Recall versus median query time",
        ),
    )


def report(rows: list[dict], out: Path, meta: dict):
    out.mkdir(exist_ok=True, parents=True)
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    (out / "raw_results.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8"
    )
    df = pd.DataFrame(rows)
    id_cols = ["id", "category", "mode", "answerable", "error"]
    timing = [
        "retrieval_ms",
        "rerank_ms",
        "generation_ms",
        "total_ms",
        "rss_mib",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "estimated_usd",
    ]
    for name, keys in (("generation", GENERATION), ("retrieval", RETRIEVAL), ("latency", timing)):
        df.reindex(columns=id_cols + keys).to_csv(out / f"{name}_metrics.csv", index=False)
    summaries = []
    for mode, group in df.groupby("mode", sort=False):
        means = group.reindex(columns=RETRIEVAL + GENERATION + timing).mean().to_dict()
        summaries.append(
            dict(
                mode=mode,
                questions=len(group),
                scored=group["mrr"].count() if "mrr" in group else 0,
                failure_rate=(group.error != "").mean(),
                p50_ms=group.total_ms.median(),
                p95_ms=group.total_ms.quantile(0.95),
                processing_ms=meta["processing_ms"],
                embedding_ms=meta["embedding_ms"],
                peak_rss_mib=meta["peak_rss_mib"],
                **means,
            )
        )
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "comparison_summary.csv", index=False)
    by_category = (
        df.reindex(columns=["mode", "category", *RETRIEVAL])
        .groupby(["mode", "category"])
        .mean()
        .reset_index()
    )
    by_category.to_csv(out / "categories.csv", index=False)
    lines = [
        "# AskYourDocsX retrieval experiment",
        "",
        f"Split **{meta['split']}** · {meta['questions']} questions · {meta['chunks']} passages. {meta['generation']}",
        "",
        "Unanswerable queries are excluded from rank metrics. MRR is truncated at five. Times include any first use in this process.",
        "",
        "| Mode | Scored | Recall@5 | MRR | nDCG@5 | p50 ms | p95 ms | Error rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            "| {mode} | {scored} | {recall@5:.3f} | {mrr:.3f} | {ndcg@5:.3f} | {p50_ms:.2f} | {p95_ms:.2f} | {failure_rate:.1%} |".format(
                **s
            )
        )
    lines += [
        "",
        "## Paired differences",
        "",
        "Mean difference with percentile 95% interval over 5,000 paired resamples. At least 20 common scored questions are required. No adjustment for multiple comparisons.",
        "",
    ]
    for metric in ("recall@5", "mrr", "ndcg@5"):
        if metric not in df:
            continue
        pivot = df.pivot(index="id", columns="mode", values=metric)
        for i, variant in enumerate(pivot.columns):
            for other in pivot.columns[:i]:
                pair = pivot[[variant, other]].dropna()
                ci = bootstrap(pair[variant].tolist(), pair[other].tolist())
                if ci:
                    lines.append(
                        f"- {metric}, {variant} minus {other} (n={len(pair)}) {ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]"
                    )
    lines += [
        "",
        "See the manifest for environment and indexing costs. Generation proxies require human review. Blank CSV cells are unmeasured or inapplicable.",
    ]
    (out / "evaluation_report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    failures = [
        "# Cases for review",
        "",
        "Includes incomplete top-five evidence, service failures, rejected citations and incorrect abstention behaviour.",
        "",
    ]
    for r in rows:
        if (
            r["error"]
            or r.get("recall@5", 1) < 1
            or r.get("correct_abstention", 1) == 0
            or r.get("rejected", 0)
            or r.get("citation_coverage", 1) < 1
        ):
            missing = ", ".join(sorted(set(r["gold"]) - set(r["ranked"])))
            failures.append(
                f"- {r['id']} · {r['mode']} · {r['question']} — {r['error'] or missing or 'inspect generated claims and citations'}"
            )
    (out / "failure_analysis.md").write_text("\n".join(failures) + "\n", encoding="utf8")
    for name, fig in figures(summary):
        fig.write_json(out / f"{name}.plotly.json", remove_uids=True)
    print("\n".join(lines[: 9 + len(summary)]))
