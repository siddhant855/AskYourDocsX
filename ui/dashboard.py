import json

import pandas as pd
import plotly.express as px
import streamlit as st

from core.config import ROOT
from evaluation.compare import figures


def dashboard():
    st.subheader("Retrieval evaluation")
    runs = {
        f"{prefix} · {split}": folder / split
        for prefix, folder in [
            ("Local", ROOT / "results"),
            ("Included", ROOT / "benchmarks" / "runs"),
        ]
        for split in ("test", "dev", "lightweight-dev")
        if (folder / split / "comparison_summary.csv").exists()
    }
    if not runs:
        st.info("No experiments found. Run python -m evaluation.evaluate --mode all.")
        return
    selected = st.selectbox("Experiment", list(runs))
    folder = runs[selected]
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    st.caption(
        f"{meta['questions']} synthetic questions · {meta['chunks']} passages · {meta['generation']}"
    )
    df = pd.read_csv(folder / "comparison_summary.csv")
    st.dataframe(
        df[["mode", "scored", "recall@5", "mrr", "ndcg@5", "p50_ms", "p95_ms", "failure_rate"]],
        hide_index=True,
        width="stretch",
    )
    for i, (_, fig) in enumerate(figures(df)):
        if i % 2 == 0:
            cols = st.columns(2)
        fig.update_layout(
            height=335,
            margin=dict(t=60, b=72, l=12, r=10),
            legend=dict(orientation="h", y=-0.24, yanchor="top", title_text=""),
            xaxis_title=None,
            yaxis_title=None,
        )
        cols[i % 2].plotly_chart(fig, width="stretch")
    if df.faithfulness_proxy.isna().all():
        st.info(
            "No measured generation scores. Faithfulness and citation comparisons require generated answers."
        )
    cats = pd.read_csv(folder / "categories.csv").dropna(subset=["recall@5"])
    st.plotly_chart(
        px.bar(
            cats,
            x="category",
            y="recall@5",
            color="mode",
            barmode="group",
            title="Evidence recall by question type",
        ),
        width="stretch",
    )
    with st.expander("Failure analysis"):
        st.text((folder / "failure_analysis.md").read_text(encoding="utf8"))
    with st.expander("Inspect retrieval results"):
        rows = [
            json.loads(line)
            for line in (folder / "raw_results.jsonl").read_text(encoding="utf8").splitlines()
        ]
        sample = st.selectbox("Question", list(dict.fromkeys(r["question"] for r in rows)))
        st.json([r for r in rows if r["question"] == sample])
    with st.expander("Download metrics"):
        for path in sorted(folder.glob("*.csv")):
            st.download_button(path.name, path.read_bytes(), path.name, "text/csv")
