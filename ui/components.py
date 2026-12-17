import html
import re
from dataclasses import replace

import streamlit as st

from core.citations import label
from core.query_processing import question
from core.rag_pipeline import Turn, ask_question
from core.session_manager import Session
from core.sparse_retriever import terms

from .sidebar import NAMES, SAMPLES, load_sample

EXAMPLES = [
    "How did Northwind revenue change between 2023 and 2024?",
    "What should I do about Aurora fault E-17?",
    "Which day does the Surat depot dispatch stock?",
]


def highlight(text: str, query: str) -> str:
    words = {
        w
        for w in terms(query)
        if len(w) >= 3
        and w not in {"the", "and", "for", "what", "does", "how", "did", "was", "are", "which"}
    }
    if not words:
        return html.escape(text)
    pattern = r"(?<!\w)(" + "|".join(map(re.escape, sorted(words))) + r")(?!\w)"
    parts = re.split(pattern, text, flags=re.I)
    return "".join(
        f"<mark>{html.escape(t)}</mark>" if i % 2 else html.escape(t) for i, t in enumerate(parts)
    )


def transcript(history: list[Turn]) -> str:
    def quoted(text: str) -> str:
        return "\n".join("    " + line for line in text.splitlines())

    return "# AskYourDocsX\n\n" + "\n\n".join(
        f"## Question\n\n{quoted(t.question)}\n\n## Answer\n\n{quoted(t.answer)}" for t in history
    )


def display(turn: Turn, session: Session, index: int):
    with st.chat_message("user"):
        st.text(turn.question)
    with st.chat_message("assistant", avatar=":material/library_books:"):
        st.text(turn.answer)
        if turn.rejected:
            st.warning("Some text failed source checks and was withheld. Check the evidence.")
        if turn.search.fallback:
            st.warning("Reranker unavailable. Showing hybrid results.")
        cited = {key for claim in turn.claims for key in claim.refs}
        st.caption(
            f"{NAMES[turn.mode]}  ·  {turn.total_ms:.0f} ms  ·  Passages {len(turn.context.sources)}"
        )
        if turn.context.sources:
            with st.expander("Supporting passages", expanded=turn.evidence_only):
                for key, item in turn.context.sources.items():
                    st.text(f"{key}  ·  {label(item)}" + ("  ·  cited" if key in cited else ""))
                    st.html(
                        '<div class="passage">'
                        + highlight(item.text, turn.context.question)
                        + "</div>"
                    )
        with st.expander("Technical details"):
            st.text(turn.context.question)
            st.write(
                f"Documents {len(session.docs)} · Chunks {len(session.index.items) if session.index else 0}"
            )
            st.json(
                dict(
                    retrieval_ms=turn.search.retrieval_ms,
                    rerank_ms=turn.search.rerank_ms,
                    generation_ms=turn.generation_ms,
                    total_ms=turn.total_ms,
                    usage=turn.usage,
                )
            )
            rows = [
                {
                    "Stage": stage,
                    "Rank": i,
                    "Source": label(session.index.items[key]),
                    "Chunk": key,
                    "Score": score,
                }
                for stage, ranking in turn.search.rankings.items()
                for i, (key, score) in enumerate(ranking, 1)
                if session.index
            ]
            st.dataframe(rows, hide_index=True, width="stretch")
            st.caption("Scores are method-specific. Reranker scores are logits.")
        with st.popover("Copy answer"):
            st.code(turn.answer, language=None, wrap_lines=True)
        rating = st.feedback("thumbs", key=f"feedback{st.session_state.epoch}_{index}_{id(turn)}")
        if rating is not None:
            turn.feedback = ("unhelpful", "helpful")[rating]


def chat(session: Session, key: str, evidence: bool, rewrite: bool):
    if not session.docs:
        st.title("Ask your documents")
        st.write("Search across files and inspect the passages behind each answer.")
        with st.container(border=True):
            st.subheader("Explore a sample collection")
            st.write(
                "Compare two annual reports, look up an Aurora sensor fault or check a depot’s dispatch day."
            )
            st.caption("4 synthetic files  ·  No personal documents needed")
            if st.button("Open sample collection", type="primary", icon=":material/arrow_forward:"):
                load_sample(session)
        st.caption(
            "Or upload PDF, Word, text, Markdown or spreadsheet files in the sidebar. Scanned pages and images require OCR."
        )
    else:
        st.subheader("Document chat")
        if evidence:
            st.caption("Evidence only  ·  Your question stays on this server.")
        else:
            st.caption(
                "Groq receives the question, selected text, filenames and any follow-up context. Check citations before relying on answers."
            )
    selected = ""
    if session.docs and not session.history:
        samples = {d.blocks[0].name for d in session.docs.values()}
        if samples == SAMPLES:
            st.caption("TRY A QUESTION")
            for example in EXAMPLES:
                if st.button(example, icon=":material/north_east:"):
                    selected = example
        else:
            st.write(
                "Your documents are ready. Ask a specific question or compare the search methods."
            )
    for i, turn in enumerate(session.history):
        display(turn, session, i)
    if session.history:
        st.download_button(
            "Download conversation",
            transcript(session.history),
            "conversation.md",
            "text/markdown",
            icon=":material/download:",
        )
    typed = st.chat_input(
        "Ask a question…" if session.docs else "Add documents to start",
        disabled=not session.docs,
        max_chars=session.config.max_question,
        key=f"q{st.session_state.epoch}",
    )
    if selected or typed:
        q = selected or typed or ""
        with st.chat_message("user"):
            st.text(q)
        area = st.empty()
        try:
            with st.spinner("Searching documents…"):
                ask_question(
                    session, q, key, evidence_only=evidence, rewrite=rewrite, emit=area.text
                )
        finally:
            area.empty()
        st.rerun()


def compare(session: Session):
    st.subheader("Compare retrieval")
    st.caption(
        "Run one question against the same collection. This view makes no generation calls. See Evaluation for measured answer quality when available."
    )
    if not session.docs:
        st.info("Add documents to compare retrieval methods.")
        return
    with st.form("compare", clear_on_submit=False):
        query = st.text_input(
            "Search query",
            max_chars=session.config.max_question,
            key=f"compare{st.session_state.epoch}",
        )
        submit = st.form_submit_button("Run comparison", type="primary")
    if submit:
        q = question(query, session.config)
        session.request()
        if session.encoder is None:
            c = session.config
            session.configure(replace(c, mode="hybrid"))
            session.configure(c)
        results = {
            mode: session.search(q, replace(session.config, mode=mode))
            for mode in ("dense", "hybrid", "rerank")
        }
        st.session_state.comparison = (q, results)
    if "comparison" not in st.session_state:
        return
    q, results = st.session_state.comparison
    st.text(q)
    for col, (mode, search) in zip(st.columns(3), results.items(), strict=True):
        with col:
            st.markdown(f"**{NAMES[mode]}**")
            if search.fallback:
                st.warning("Reranker unavailable. See hybrid results.")
                continue
            st.caption(
                f"Sources {len({x.source.doc_id for x in search.hits})} · {search.retrieval_ms + search.rerank_ms:.1f} ms"
            )
            for i, item in enumerate(search.hits, 1):
                with st.container(border=True):
                    st.text(f"{i}. {label(item)}")
                    st.html('<div class="passage">' + highlight(item.text, q) + "</div>")
