from streamlit.testing.v1 import AppTest

from core.config import ROOT


def test_empty_and_sample_chat_reruns(monkeypatch):
    # Streamlit 1.53 AppTest serializes a single segmented choice as individual characters.
    monkeypatch.setattr("streamlit.segmented_control", lambda *a, **kw: "Chat")
    monkeypatch.setattr("streamlit.feedback", lambda *a, **kw: None)
    monkeypatch.setattr("streamlit.secrets", {})
    monkeypatch.setenv("MODE", "bm25")
    monkeypatch.setenv("GROQ_API_KEY", "")
    test = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert not test.exception and test.chat_input[0].disabled
    next(button for button in test.button if button.label == "Open sample collection").click().run()
    assert not test.exception and len(test.session_state["workspace"].docs) == 4
    workspace = test.session_state["workspace"]
    index = workspace.index
    test.chat_input[0].set_value("What is E-17?").run()
    assert workspace.index is index and len(workspace.history) == 1
    assert workspace.history[0].search.hits[0].source.section == "Fault code E-17"
    next(button for button in test.button if button.label == "Clear session").click().run()
    assert not workspace.docs and not workspace.history and not test.exception
