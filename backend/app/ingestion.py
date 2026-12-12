import csv
import io
import json
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

from docx import Document as DocxDocument
from openpyxl import load_workbook
from pptx import Presentation
from pypdf import PdfReader


SUPPORTED = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".json", ".jsonl",
    ".xml", ".yaml", ".yml", ".html", ".htm", ".txt", ".md", ".rtf",
    ".log", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp",
}
LEGACY_UNSUPPORTED = {".doc", ".ppt", ".xls", ".rtfd"}


class ExtractionError(ValueError):
    def __init__(self, code: str, message: str, suggested_action: str):
        super().__init__(message)
        self.code = code
        self.suggested_action = suggested_action


class _HTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        if data.strip():
            self.parts.append(data.strip())


def extract_text(filename: str, data: bytes, password: str | None = None) -> str:
    ext = Path(filename).suffix.lower()
    if not ext:
        raise ExtractionError("MISSING_EXTENSION", "The file has no extension.", "Add a supported file extension.")
    if ext in LEGACY_UNSUPPORTED:
        raise ExtractionError("LEGACY_FORMAT_UNSUPPORTED", f"{ext} is a legacy binary format and is not supported safely.", "Convert the file to DOCX, PPTX, or XLSX and upload it again.")
    if ext not in SUPPORTED:
        raise ExtractionError("UNSUPPORTED_FORMAT", f"Unsupported format: {ext}", "Upload a supported document, data, text, or image format.")
    if not data:
        raise ExtractionError("EMPTY_FILE", "The file is empty.", "Upload a file containing extractable content.")

    try:
        if ext == ".pdf":
            reader = PdfReader(io.BytesIO(data), strict=False)
            if reader.is_encrypted:
                if not password:
                    raise ExtractionError("PASSWORD_REQUIRED", "The PDF is encrypted and requires a password.", "Supply the PDF password and retry.")
                try:
                    decrypt_result = reader.decrypt(password)
                except Exception as exc:
                    raise ExtractionError("PDF_DECRYPTION_FAILED", f"PDF decryption failed: {exc}", "Verify the supplied password.") from exc
                if decrypt_result == 0:
                    raise ExtractionError("INVALID_PASSWORD", "The supplied PDF password is invalid.", "Verify the password and retry.")
            text = "\n".join((page.extract_text() or "").strip() for page in reader.pages)
            if text.strip():
                return text
            try:
                from PIL import Image
                import fitz
                import pytesseract

                doc = fitz.open(stream=data, filetype="pdf")
                ocr_parts = []
                for page in doc:
                    pix = page.get_pixmap(dpi=200)
                    image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    ocr_parts.append(pytesseract.image_to_string(image))
                doc.close()
                return "\n".join(ocr_parts)
            except Exception as exc:
                raise ExtractionError("OCR_FAILED", f"No text could be extracted and OCR was unavailable: {exc}", "Install OCR dependencies or upload a text-searchable PDF.") from exc

        if ext == ".docx":
            doc = DocxDocument(io.BytesIO(data))
            lines = [p.text for p in doc.paragraphs if p.text.strip()]
            lines.extend(" | ".join(cell.text.strip() for cell in row.cells) for table in doc.tables for row in table.rows)
            return "\n".join(lines)

        if ext == ".pptx":
            presentation = Presentation(io.BytesIO(data))
            lines = []
            for slide_number, slide in enumerate(presentation.slides, start=1):
                lines.append(f"Slide {slide_number}")
                for shape in slide.shapes:
                    if getattr(shape, "has_text_frame", False) and shape.text.strip():
                        lines.append(shape.text)
                    if getattr(shape, "has_table", False):
                        lines.extend(" | ".join(str(cell.text) for cell in row.cells) for row in shape.table.rows)
            return "\n".join(lines)

        if ext == ".xlsx":
            workbook = load_workbook(io.BytesIO(data), data_only=True, read_only=True)
            lines = []
            for sheet in workbook.worksheets:
                lines.append(f"Sheet: {sheet.title}")
                for row in sheet.iter_rows(values_only=True):
                    values = [str(value) for value in row if value is not None]
                    if values:
                        lines.append(" | ".join(values))
            return "\n".join(lines)

        if ext == ".csv":
            text = data.decode("utf-8-sig", errors="strict")
            return "\n".join(" | ".join(row) for row in csv.reader(io.StringIO(text)))

        if ext == ".json":
            value = json.loads(data.decode("utf-8-sig"))
            return json.dumps(value, indent=2, ensure_ascii=False)

        if ext == ".jsonl":
            rows = [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]
            return "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)

        if ext == ".xml":
            root = ET.fromstring(data)
            lines = []
            for elem in root.iter():
                parts = [elem.tag]
                if elem.text and elem.text.strip():
                    parts.append(elem.text.strip())
                if len(parts) > 1:
                    lines.append(" = ".join(parts))
            return "\n".join(lines)

        if ext in {".yaml", ".yml"}:
            try:
                import yaml
                value = yaml.safe_load(data.decode("utf-8-sig"))
                return yaml.safe_dump(value, sort_keys=False, allow_unicode=True)
            except ImportError as exc:
                raise ExtractionError("PARSER_DEPENDENCY_MISSING", "YAML support is not installed.", "Install the PyYAML dependency.") from exc

        if ext in {".html", ".htm"}:
            parser = _HTMLTextExtractor()
            parser.feed(data.decode("utf-8-sig", errors="strict"))
            return "\n".join(parser.parts)

        if ext == ".rtf":
            try:
                from striprtf.striprtf import rtf_to_text
                return rtf_to_text(data.decode("utf-8-sig", errors="replace"))
            except ImportError as exc:
                raise ExtractionError("PARSER_DEPENDENCY_MISSING", "RTF support is not installed.", "Install the striprtf dependency.") from exc

        if ext in {".txt", ".md", ".log"}:
            return data.decode("utf-8-sig", errors="strict")

        if ext in {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}:
            try:
                from PIL import Image
                import pytesseract

                image = Image.open(io.BytesIO(data))
                image.verify()
                image = Image.open(io.BytesIO(data))
                return pytesseract.image_to_string(image)
            except Exception as exc:
                raise ExtractionError("IMAGE_OCR_FAILED", f"Image OCR failed: {exc}", "Install Tesseract OCR and verify the image file.") from exc
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError("PARSER_ERROR", f"Could not parse {filename}: {exc}", "Verify that the file is valid and not corrupt; convert it if needed.") from exc

    raise ExtractionError("NO_TEXT", "No extractable text was found.", "Upload a text-searchable document or scan with OCR.")


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    lines = [" ".join(line.split()) if line.strip() else "" for line in text.splitlines()]
    clean = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if not clean:
        return []
    if chunk_size <= overlap:
        raise ExtractionError("INVALID_CHUNK_CONFIG", "chunk_size must be greater than overlap.", "Use a smaller overlap or a larger chunk size.")
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        if end < len(clean):
            minimum_boundary = start + chunk_size // 2
            paragraph_boundary = clean.rfind("\n\n", start, end)
            sentence_boundary = max(
                clean.rfind(". ", start, end),
                clean.rfind("? ", start, end),
                clean.rfind("! ", start, end),
            )
            word_boundary = clean.rfind(" ", start, end)
            if paragraph_boundary >= minimum_boundary:
                end = paragraph_boundary + 1
            elif sentence_boundary >= minimum_boundary:
                end = sentence_boundary + 1
            elif word_boundary >= minimum_boundary:
                end = word_boundary
        chunk = clean[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(clean):
            break
        start = max(start + 1, end - overlap)
        while start < len(clean) and clean[start].isspace():
            start += 1
    return chunks

