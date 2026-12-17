from dataclasses import replace

import streamlit as st

from core.config import BGE, MINI, MODES, Problem
from core.document_loader import TYPES
from core.session_manager import Session
from evaluation.dataset import files

NAMES = {
    "dense": "Dense · FAISS",
    "bm25": "Keyword · BM25",
    "hybrid": "Hybrid · RRF",
    "rerank": "Hybrid + reranker",
}
SAMPLES = {"Northwind-2023.md", "Northwind-2024.md", "Aurora-manual.md", "Depot-register.csv"}


def reset_widgets():
    st.session_state.epoch += 1
    st.session_state.pop("comparison", None)
    st.rerun()


def load_sample(session: Session):
    add(session, [(n, data) for n, data in files() if n in SAMPLES])


def add(session: Session, uploads: list[tuple[str, bytes]]):
    session.request()
    bar = st.progress(0.0, text="Preparing index…")
    try:

        def progress(f: float) -> None:
            bar.progress(f, text="Embedding passages…")

        count = session.process_file(uploads, progress)
    finally:
        bar.empty()
    st.session_state.notice = (
        f"Processed {count} new document{'s' if count != 1 else ''}. "
        f"Skipped {len(uploads) - count} duplicate{'s' if len(uploads) - count != 1 else ''}."
    )
    reset_widgets()


def controls(session: Session, has_key: bool) -> tuple[bool, bool]:
    c = session.config
    with st.sidebar:
        st.markdown("### :material/library_books: AskYourDocsX")
        st.caption("DOCUMENT WORKSPACE")
        uploads = st.file_uploader(
            "Add documents",
            type=list(TYPES),
            accept_multiple_files=True,
            max_upload_size=c.max_mb,
            key=f"files{st.session_state.epoch}",
            help=f"Up to {c.max_docs} files · PDF, DOCX, TXT, MD, CSV, XLSX. Images need OCR.",
        )
        submit = st.button(
            "Process files",
            type="primary",
            icon=":material/add:",
            width="stretch",
            disabled=not uploads,
        )
        sample = st.button(
            "Load sample documents",
            width="stretch",
            icon=":material/science:",
            disabled=bool(session.docs),
        )
        if session.docs:
            st.caption(
                f"{len(session.docs)} DOCUMENTS  ·  {len(session.index.items) if session.index else 0} PASSAGES"
            )
            for digest, doc in session.docs.items():
                left, right = st.columns([4, 1], vertical_alignment="center")
                left.text(doc.blocks[0].name)
                if right.button("×", key=digest, help="Remove document"):
                    session.remove(digest)
                    reset_widgets()
        st.divider()
        selected = st.selectbox(
            "Retrieval method",
            MODES,
            index=MODES.index(c.mode),
            format_func=lambda mode: NAMES[mode],
            key="method",
        )
        with st.expander("Search settings"):
            with st.form("settings"):
                model = st.selectbox("Embedding model", [BGE, MINI], index=int(c.embedding == MINI))
                strategies = ["recursive", "fixed", "semantic"]
                strategy = st.selectbox("Chunking", strategies, index=strategies.index(c.strategy))
                size = st.number_input("Characters per chunk", c.minimum, c.maximum, c.size)
                overlap = st.number_input("Overlap", 0, c.maximum, c.overlap)
                threshold = st.slider("Semantic threshold", -1.0, 1.0, c.threshold)
                dense = st.number_input("Dense candidates", 1, 200, c.dense_k)
                sparse = st.number_input("BM25 candidates", 1, 200, c.sparse_k)
                constant = st.number_input("RRF constant", 1, value=c.constant)
                dw = st.number_input("Dense weight", 0.0, 10.0, c.dense_weight)
                sw = st.number_input("BM25 weight", 0.0, 10.0, c.sparse_weight)
                candidates = st.number_input("Rerank candidates", 1, 100, c.candidates)
                final = st.number_input("Final passages", 1, 100, c.final_k)
                history = st.number_input("Prior questions", 0, 20, c.history)
                ocr = st.checkbox(
                    "Enable OCR", value=c.ocr, help="Applies to new uploads. Requires Tesseract."
                )
                verify = st.checkbox(
                    "Check wording and numbers",
                    value=c.verify,
                    help="Conservative overlap check. May reject paraphrases.",
                )
                apply = st.form_submit_button("Apply settings")
        evidence = st.toggle("Evidence only", value=not has_key, disabled=not has_key)
        rewrite = st.toggle("Resolve follow-ups", value=True)
        if not has_key:
            st.caption("Set GROQ_API_KEY for generated answers.")
        if st.button("Clear conversation", width="stretch", disabled=not session.history):
            session.history.clear()
            reset_widgets()
        if st.button("Clear session", width="stretch"):
            session.clear()
            reset_widgets()
        with st.expander("Privacy and limits"):
            st.write(
                f"Uploads are processed in server memory. Remove files or clear the session to discard the active index and chat. Idle workspaces expire after {c.idle_minutes} minutes, checked every minute while connected. Streamlit may retain disconnected session state briefly."
            )
            st.write(
                "With generation on, Groq receives your question, any prior questions used for follow-ups, selected passages and their filenames. Evidence-only search skips Groq. Models may download from Hugging Face. Avoid confidential data on shared demos."
            )
        new = replace(c, mode=selected)
        if apply:
            new = replace(
                new,
                embedding=model,
                strategy=strategy,
                size=size,
                overlap=overlap,
                threshold=threshold,
                dense_k=dense,
                sparse_k=sparse,
                constant=constant,
                dense_weight=dw,
                sparse_weight=sw,
                candidates=candidates,
                final_k=final,
                history=history,
                ocr=ocr,
                verify=verify,
            )
        if new != c:
            with st.spinner("Applying settings…"):
                session.configure(new)
            st.session_state.pop("comparison", None)
        if submit:
            if len(uploads) > c.max_docs:
                raise Problem("Too many selected files.")
            add(session, [(file.name, file.getvalue()) for file in uploads])
        if sample:
            load_sample(session)
    return evidence, rewrite
