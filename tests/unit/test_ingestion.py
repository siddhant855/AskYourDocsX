import io
import tempfile
from zipfile import ZipFile

import docx
import pymupdf
import pytest
from openpyxl import Workbook

from core.chunking import split_text
from core.config import MINI, Config, Problem
from core.document_loader import clean, read_data


def test_presets():
    c = Config.load({"PRESET": "lightweight", "OCR": "true", "MAX_MB": "4", "DENSE_WEIGHT": "0.4"})
    assert c.embedding == MINI and c.ocr and c.max_mb == 4 and c.dense_weight == 0.4
    assert Config.load({"PRESET": "advanced"}).mode == "rerank"


@pytest.mark.parametrize(
    "env",
    [
        {"OCR": "maybe"},
        {"OVERLAP": "500"},
        {"MAX_MB": "0"},
        {"DEVICE": "bad"},
        {"HISTORY": "none"},
        {"CONTEXT_TOKENS": "8100"},
        {"MODE": "fake"},
    ],
)
def test_invalid_config(env):
    with pytest.raises(Problem):
        Config.load(env)


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("t.txt", b""),
        ("t.md", b"  "),
        ("bad.pdf", b"bogus"),
        ("t.docx", b"incomplete"),
        ("t.xlsx", b"broken"),
        ("t.bin", b"data"),
        ("../a.txt", b"path"),
        ("t.txt", b"a\0b"),
        ("foo.jpg", b"bad"),
        ("t.csv", b'a,b\n"oops'),
        ("x.txt", b"\xff\xff"),
        ("x.txt", b"%PDF-spoof"),
    ],
)
def test_invalid_uploads(tmp_path, monkeypatch, name, data):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(Problem):
        read_data(name, data, Config())
    assert not list(tmp_path.iterdir())


def test_limits():
    with pytest.raises(Problem, match="size"):
        read_data("big.txt", b"x" * 1048577, Config(max_mb=1))
    with pytest.raises(Problem, match="extracted"):
        read_data("t.txt", b"long", Config(max_chars=2))
    with pytest.raises(Problem, match="column"):
        read_data("t.csv", b"a," * 257, Config())
    f = io.BytesIO()
    with ZipFile(f, "w") as z:
        z.writestr("file", "abc")
    with pytest.raises(Problem, match="archive"):
        read_data("fake.docx", f.getvalue(), Config())


def test_pdf_page_numbers_and_encryption():
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page().insert_text((70, 100), "Blue sky")
        data = pdf.tobytes()
        locked = pdf.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="reader"
        )
    (block,) = read_data("Test.PDF", data, Config())
    assert block.page == 2 and block.text == "Blue sky"
    with pytest.raises(Problem, match="Unlock"):
        read_data("x.pdf", locked, Config())
    with pytest.raises(Problem, match="page limit"):
        read_data("x.pdf", data, Config(max_pages=1))


def test_docx_heading_table_and_text():
    d = docx.Document()
    d.add_heading("Sales", level=1)
    d.add_paragraph("A summary")
    t = d.add_table(rows=1, cols=2)
    t.cell(0, 0).text = "Blue"
    t.cell(0, 1).text = "15"
    d.add_paragraph("After")
    f = io.BytesIO()
    d.save(f)
    result = read_data("test.docx", f.getvalue(), Config())
    assert [x.text for x in result] == ["A summary", "Blue | 15", "After"]
    assert all(x.section == "Sales" and x.page is None for x in result)
    assert result[1].row == 1


def test_xlsx_skips_uncached_formula_and_preserves_sheet():
    book = Workbook()
    sheet = book.active
    sheet.title = "May"
    sheet.append(["item", "count", "formula"])
    sheet.append(["alpha", 3, "=1+2"])
    out = io.BytesIO()
    book.save(out)
    (row,) = read_data("test.xlsx", out.getvalue(), Config())
    assert (row.text, row.sheet, row.row) == ("item = alpha | count = 3", "May", 2)


def test_csv_and_unicode():
    assert clean("  Cafe\u0301  \t lime\r\n\n\n A ") == "Café lime\n\n A"
    row = read_data("t.csv", b'Name,Units\n\n"M, K",19', Config())[0]
    assert row.text == "Name = M, K | Units = 19" and row.row == 3
    assert len(row.doc_id) == 64 and row.page is None


def test_fixed_overlap_and_duplicates():
    blocks = read_data("file.txt", b"0123456789a", Config())
    chunks = split_text(blocks * 2, Config(strategy="fixed", size=5, minimum=1, overlap=2))
    assert [c.text for c in chunks] == ["01234", "34567", "6789a"]
    with pytest.raises(Problem):
        split_text(blocks, Config(strategy="fixed", size=5, minimum=1, overlap=2, max_chunks=1))


def test_recursive_bounds(session):
    blocks = read_data("m.md", b"# Part\n" + b"first sentence. " * 40, Config())
    encoder = session.factory(Config())
    chunks = split_text(blocks, Config(overlap=15), encoder)
    assert all(
        ch.source.section == "Part" and ch.text.startswith("Part\n") and encoder.fits(ch.text)
        for ch in chunks
    )


def test_semantic_breaks(session):
    c = Config(strategy="semantic", overlap=0, minimum=1)
    blocks = read_data("m.md", b"Red fruit. Blue sky.", c)
    with pytest.raises(Problem):
        split_text(blocks, c)
    assert [x.text for x in split_text(blocks, c, session.factory(c))] == [
        "Red fruit.",
        "Blue sky.",
    ]


@pytest.mark.ocr
@pytest.mark.parametrize("kind", ["png", "jpg", "pdf"])
def test_scans(kind):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (850, 170), "white")
    ImageDraw.Draw(image).text(
        (25, 30), "Report number 734", font=ImageFont.truetype("DejaVuSans.ttf", 60), fill="black"
    )
    data = io.BytesIO()
    image.save(data, format="JPEG" if kind == "jpg" else "PNG")
    blob = data.getvalue()
    if kind == "pdf":
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=850, height=170)
            page.insert_image(page.rect, stream=blob)
            blob = pdf.tobytes()
    assert "734" in read_data("scan." + kind, blob, Config(ocr=True))[0].text


def test_optional_ocr_error_is_isolated(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "pytesseract", None)
    with pytest.raises(Problem, match="OCR"):
        read_data("image.jpg", b"input", Config(ocr=True))
    assert read_data("example.txt", b"text", Config(ocr=True))[0].text == "text"
