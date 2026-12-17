"""AskYourDocsX Streamlit entry point."""

import logging
import os

import streamlit as st
from dotenv import load_dotenv

from core.config import ROOT, Config, Problem
from core.session_manager import Session
from ui.components import chat, compare
from ui.dashboard import dashboard
from ui.sidebar import controls, reset_widgets

st.set_page_config(page_title="AskYourDocsX", page_icon=":material/library_books:", layout="wide")
st.html("""<style>
.block-container{max-width:1120px;padding-top:3.8rem;padding-bottom:4rem}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.65rem}
h1,h2,h3{letter-spacing:-.035em}
.passage{white-space:pre-wrap;overflow-wrap:anywhere;border-left:3px solid #30988a;padding:.6rem 1rem;margin:.3rem 0 1rem;background:#3ba5940c;line-height:1.65}
mark{background:#ffe695;color:#242d37;border-radius:3px}
@media(max-width:700px){.block-container{padding:3.6rem 1rem 5rem}}
</style>""")


def secret() -> str:
    key = os.getenv("GROQ_API_KEY", "")
    if key:
        return key
    try:
        return str(st.secrets.get("GROQ_API_KEY", ""))
    except FileNotFoundError:
        return ""


@st.fragment(run_every=60)
def expire(session: Session):
    if session.expire():
        reset_widgets()


def main():
    load_dotenv(ROOT / ".env")
    key = secret()
    state = st.session_state
    if "workspace" not in state:
        state.workspace = Session(Config.load())
        state.epoch = 0
    session = state.workspace
    expire(session)
    view = st.segmented_control(
        "Workspace",
        ["Chat", "Compare", "Evaluation"],
        default="Chat",
        selection_mode="single",
        label_visibility="collapsed",
    )
    if view == "Evaluation":
        dashboard()
        return
    evidence, rewrite = controls(session, bool(key))
    if notice := state.pop("notice", None):
        st.success(notice)
    if view == "Compare":
        compare(session)
    else:
        chat(session, key, evidence, rewrite)


try:
    main()
except Problem as err:
    st.error(str(err))
except Exception as err:
    logging.getLogger("askyourdocsx").error(
        "workspace_error", extra={"error_type": type(err).__name__}
    )
    st.error("Operation failed. Check your settings and retry with a smaller document.")
