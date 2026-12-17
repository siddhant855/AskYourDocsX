"""Opt-in Chromium test of the local app with only synthetic files."""

import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pymupdf
from docx import Document

from core.config import ROOT

URL = "http://127.0.0.1:8599"


def exercise(folder: Path):
    from playwright.sync_api import sync_playwright

    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "The workshop starts at noon.")
        pdf.save(str(folder / "notice.pdf"))
    word = Document()
    word.add_paragraph("Only final year students may apply.")
    word.save(str(folder / "entry.docx"))
    plain = folder / "plain.txt"
    plain.write_text("The venue is Lakeside campus.")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("BROWSER_EXECUTABLE") or None)
        page = browser.new_page(viewport={"width": 1480, "height": 990})
        page.set_default_timeout(90000)
        page.goto(URL)

        def click(name: str):
            page.get_by_text(name, exact=True).click()

        click("Open sample collection")
        page.get_by_text("TRY A QUESTION").wait_for()
        page.get_by_text("Your question stays on this server", exact=False).wait_for(timeout=5000)
        click("How did Northwind revenue change between 2023 and 2024?")
        page.get_by_text("Supporting passages", exact=True).wait_for()
        page.get_by_text("Technical details", exact=True).wait_for()
        click("Compare")
        page.get_by_label("Search query", exact=True).fill("What does E-17 mean?")
        click("Run comparison")
        page.get_by_text("1. Aurora-manual.md, Fault code E-17", exact=True).nth(2).wait_for()
        click("Evaluation")
        page.get_by_text("Evidence recall by question type", exact=True).first.wait_for()
        click("Chat")
        click("Clear session")
        page.get_by_text("Open sample collection", exact=True).wait_for()
        upload = page.locator("input[type=file]")
        upload.set_input_files(list(folder.iterdir()))
        click("Process files")
        page.get_by_text("Processed 3 new documents.", exact=False).wait_for()
        upload.set_input_files(plain)
        click("Process files")
        page.get_by_text("Skipped 1 duplicate", exact=False).wait_for()
        page.get_by_role("button", name="×", exact=True).first.click()
        page.get_by_text("2 DOCUMENTS", exact=False).wait_for()
        browser.close()


def main():
    env = dict(os.environ, GROQ_API_KEY="", MODE="hybrid")
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.address=127.0.0.1",
            "--server.port=8599",
        ],
        cwd=ROOT,
        env=env,
    )
    try:
        for _ in range(45):
            if server.poll() is not None:
                raise RuntimeError("Streamlit could not start.")
            try:
                with urlopen(URL + "/_stcore/health", timeout=1) as result:
                    if result.read() == b"ok":
                        break
            except OSError:
                time.sleep(0.4)
        else:
            raise RuntimeError("Health check failed.")
        with TemporaryDirectory() as folder:
            exercise(Path(folder))
        print(
            "Passed health, sample chat, comparison, dashboard, reset, three file types, duplicate and removal checks."
        )
    finally:
        server.terminate()
        server.wait(timeout=15)


if __name__ == "__main__":
    main()
