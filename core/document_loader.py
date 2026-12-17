"""Parse upload bytes without writing paths based on client filenames."""

import csv
import hashlib
import re
import unicodedata
from dataclasses import dataclass, replace
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

from defusedxml.ElementTree import fromstring

from .config import Config, Problem

TYPES = ("txt", "md", "csv", "docx", "xlsx", "pdf", "png", "jpg", "jpeg")


@dataclass(frozen=True)
class Block:
    text: str
    name: str
    digest: str
    kind: str
    page: int | None = None
    section: str = ""
    sheet: str = ""
    row: int | None = None

    @property
    def doc_id(self) -> str:
        return self.digest


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f\u202a-\u202e\u2066-\u2069]", "", text)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[^\S\n]+", " ", text)).strip()


def validate(name: str, data: bytes, c: Config) -> Block:
    if not data:
        raise Problem("The file is empty.")
    if len(data) > c.max_mb * 1024**2:
        raise Problem("Upload exceeds the file size limit.")
    ext = Path(name).suffix[1:].lower()
    if (
        ext not in TYPES
        or len(name) > 180
        or any(ch in name for ch in "\\/\n\r")
        or clean(name) != name
    ):
        raise Problem("Unsupported file type or invalid filename.")
    if ext in ("png", "jpg", "jpeg") and not c.ocr:
        raise Problem("Enable OCR to read images.")
    return Block("", name, hashlib.sha256(data).hexdigest(), ext)


def _office(data: bytes, kind: str):
    with ZipFile(BytesIO(data)) as z:
        parts = z.infolist()
        root = "word/document.xml" if kind == "docx" else "xl/workbook.xml"
        if (
            len(parts) > 2000
            or sum(p.file_size for p in parts) > 40 * 1024**2
            or root not in z.namelist()
            or any(p.flag_bits & 1 or p.filename.lower().endswith("vbaproject.bin") for p in parts)
        ):
            raise Problem("Invalid, encrypted or oversized Office archive.")
        if kind == "docx":
            for info in parts:
                if info.filename.endswith((".xml", ".rels")):
                    fromstring(z.read(info), forbid_dtd=True)


def _table(rows, base: Block):
    headers: list[str] = []
    for i, row in enumerate(rows, 1):
        if i > 20000 or len(row) > 256:
            raise Problem("Table exceeds the row or column limit.")
        values = [clean(str(v)) if v is not None else "" for v in row]
        if not any(values):
            continue
        if not headers:
            headers = values
            continue
        pairs = []
        for j, val in enumerate(values):
            title = headers[j] if j < len(headers) and headers[j] else f"Column {j + 1}"
            if val:
                pairs.append(f"{title} = {val}")
        yield replace(base, row=i, text=" | ".join(pairs))


def _ocr(data: bytes, ext: str) -> str:
    try:
        import pytesseract
        from PIL import Image

        with Image.open(BytesIO(data)) as image:
            if image.width * image.height > 14000000 or image.format != (
                "PNG" if ext == "png" else "JPEG"
            ):
                raise Problem("Image type or dimensions are unsupported.")
            return pytesseract.image_to_string(image, timeout=12)
    except (ImportError, OSError, RuntimeError) as err:
        raise Problem(
            "OCR failed. Check the image, optional packages and Tesseract installation."
        ) from err


def _parse(b: Block, data: bytes, c: Config):
    if b.kind in ("jpg", "png", "jpeg"):
        yield replace(b, text=_ocr(data, b.kind))
    elif b.kind == "pdf":
        import pymupdf

        if not data.startswith(b"%PDF-"):
            raise Problem("Invalid PDF header.")
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise Problem("Unlock this PDF before uploading.")
            if len(pdf) > c.max_pages:
                raise Problem("PDF exceeds the page limit.")
            for i, page in enumerate(pdf, 1):
                text = page.get_text("text", sort=True)
                if not text.strip() and c.ocr:
                    if page.rect.get_area() * 4 > 13500000:
                        raise Problem("Page too large for OCR.")
                    text = _ocr(page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png"), "png")
                yield replace(b, page=i, text=text)
    elif b.kind == "xlsx":
        from openpyxl import load_workbook

        _office(data, b.kind)
        book = load_workbook(BytesIO(data), read_only=True, data_only=True, keep_links=False)
        try:
            if len(book.worksheets) > c.max_pages:
                raise Problem("Too many sheets.")
            for ws in book.worksheets:
                if (ws.max_row or 0) > 20000 or (ws.max_column or 0) > 256:
                    raise Problem("Sheet too large.")
                yield from _table(ws.iter_rows(values_only=True), replace(b, sheet=clean(ws.title)))
        finally:
            book.close()
    elif b.kind == "docx":
        from docx import Document
        from docx.text.paragraph import Paragraph

        _office(data, b.kind)
        doc = Document(BytesIO(data))
        paragraphs = []
        for item in doc.iter_inner_content():
            if isinstance(item, Paragraph) and not getattr(item.style, "name", "").startswith(
                "Heading"
            ):
                paragraphs.append(item.text)
                continue
            if paragraphs:
                yield replace(b, text="\n".join(paragraphs))
            paragraphs = []
            if isinstance(item, Paragraph):
                b = replace(b, section=clean(item.text))
            else:
                if len(item.rows) > 2000 or len(item.columns) > 128:
                    raise Problem("Word table too large.")
                for i, r in enumerate(item.rows, 1):
                    yield replace(b, text=" | ".join(cell.text for cell in r.cells), row=i)
        if paragraphs:
            yield replace(b, text="\n".join(paragraphs))
    else:
        text = data.decode("utf-8-sig")
        if "\0" in text or data.startswith((b"%PDF-", b"PK\x03\x04")):
            raise Problem("Expected UTF-8 text.")
        if b.kind == "csv":
            yield from _table(csv.reader(StringIO(text, newline=""), strict=True), b)
        elif b.kind == "md":
            parts = re.split(r"(?m)^#{1,6}[ \t]+([^\r\n]+)\r?$", text)
            yield replace(b, text=parts[0])
            for i in range(1, len(parts), 2):
                yield replace(b, section=clean(parts[i]), text=parts[i + 1])
        else:
            yield replace(b, text=text)


def read_data(name: str, data: bytes, c: Config) -> list[Block]:
    b = validate(name, data, c)
    blocks: list[Block] = []
    total = 0
    try:
        for part in _parse(b, data, c):
            body = clean(part.text)
            if not body:
                continue
            total += len(body) + len(part.section) + len(part.sheet)
            if total > c.max_chars or len(blocks) >= c.max_chunks:
                raise Problem("Too much extracted text or too many rows.")
            blocks.append(replace(part, text=body))
    except Problem:
        raise
    except Exception:
        raise Problem("Cannot parse this file. Check its format, encoding or integrity.") from None
    if not blocks:
        raise Problem("No readable text. For scans, enable OCR.")
    return blocks
