from fastapi import APIRouter, HTTPException, UploadFile, File, Form
""" from services.Sliding_Window.overlapping_window import OverlappingWindow
from services.Sliding_Window.overlapping_window_char import OverlappingWindowChar
from schemas.response import PredictionResponse
from schemas.request import ClassificationRequest
from services.predictor import predict_text """
from typing import Literal, Optional
import io
from docx import Document
import re
import pymupdf
from backend.services.Sliding_Window.overlapping_window import OverlappingWindow
from backend.services.Sliding_Window.overlapping_window_char import OverlappingWindowChar
from backend.schemas.response import PredictionResponse
from backend.schemas.request import ClassificationRequest
from backend.services.predictor import predict_text
from collections import Counter

PAGE_NUMBER_PATTERNS = (
    r"^\d+$",
    r"^Page\s+\d+$",
    r"^\d+\s*/\s*\d+$",
    r"^\d+\s+of\s+\d+$",
)

AUTHOR_PATTERNS = (
    "doi",
    "orcid",
    "@",
    "received",
    "accepted",
    "published",
    "copyright",
)

router = APIRouter()

def remove_headers(pages: list[str]) -> list[str]:
    header_counter = Counter()

    for page in pages[1:]:
        lines = [l.strip() for l in page.splitlines() if l.strip()]

        for line in lines[:3]:
            if len(line.split()) <= 15:
                header_counter[line] += 1

    repeated = {
        line
        for line, count in header_counter.items()
        if count >= 2
    }

    cleaned = []

    for i, page in enumerate(pages):
        lines = page.splitlines()

        if i > 0:
            while lines and lines[0].strip() in repeated:
                lines.pop(0)

        cleaned.append("\n".join(lines))

    return cleaned

def remove_footers(pages: list[str]) -> list[str]:
    footer_counter = Counter()

    for page in pages[1:]:
        lines = [l.strip() for l in page.splitlines() if l.strip()]

        for line in lines[-3:]:
            if len(line.split()) <= 15:
                footer_counter[line] += 1

    repeated = {
        line
        for line, count in footer_counter.items()
        if count >= 2
    }

    cleaned = []

    for page in pages:
        lines = page.splitlines()

        while lines and lines[-1].strip() in repeated:
            lines.pop()

        cleaned.append("\n".join(lines))

    return cleaned

def remove_page_numbers(pages: list[str]) -> list[str]:
    cleaned = []

    for page in pages:
        lines = page.splitlines()

        new_lines = []

        for line in lines:
            stripped = line.strip()

            if any(
                re.fullmatch(pattern, stripped, re.IGNORECASE)
                for pattern in PAGE_NUMBER_PATTERNS
            ):
                continue

            new_lines.append(line)

        cleaned.append("\n".join(new_lines))

    return cleaned

def get_window_config_words(text: str):
    word_count = len(text.split())

    if word_count < 50:
        return None, None
    elif word_count < 200:
        return word_count, word_count 
    elif word_count < 1000:
        return 400, 200
    else:
        return 500, 250


def get_window_config_chars(text: str):
    char_count = len(text)

    if char_count < 300:
        return None, None
    elif char_count < 1200:
        return char_count, char_count
    elif char_count < 6000:
        return 2400, 1200
    else:
        return 3000, 1500


def get_window_config(text: str, window_type: str):
    if window_type == "words":
        return get_window_config_words(text)
    elif window_type == "chars":
        return get_window_config_chars(text)
    else:
        raise HTTPException(status_code=400, detail=f"Invalid window_type '{window_type}'. Must be 'words' or 'chars'.")


def build_window(window_type: str, block_size: int, stride: int, model_name: str, model_type: str):
    if window_type == "words":
        return OverlappingWindow(
            block_size=block_size,
            stride=stride,
            model_name=model_name,
            model_type=model_type
        )
    elif window_type == "chars":
        return OverlappingWindowChar(
            block_size=block_size,
            stride=stride,
            model_name=model_name,
            model_type=model_type
        )

SECTION_HEADERS = (
    "abstract",
    "summary",
    "executive summary",
    "introduction",
    "1 introduction",
)

END_HEADERS = (
    "references",
    "bibliography",
    "works cited",
    "acknowledgements",
    "acknowledgments",
    "appendix",
)


def clean_extracted_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text = re.sub(r"\n{3,}", "\n\n", text)

    lines = [l.strip() for l in text.split("\n")]

    start = 0

    for i, line in enumerate(lines):
        lower = line.lower()

        if any(lower.startswith(header) for header in SECTION_HEADERS):
            start = i + 1
            break

    if start == 0:
        while (
            start < min(15, len(lines))
            and (
                len(lines[start].split()) <= 8
                or any(p in lines[start].lower() for p in AUTHOR_PATTERNS)
            )
        ):
            start += 1

    end = len(lines)

    for i in range(start, len(lines)):
        lower = lines[i].lower()

        if any(lower.startswith(h) for h in END_HEADERS):
            end = i
            break

    text = "\n".join(lines[start:end])

    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()

async def extract_text_from_file(file: UploadFile) -> str:
    content = await file.read()
    ext = file.filename.split(".")[-1].lower()

    if ext == "txt":
        text = content.decode("utf-8", errors="replace")
    elif ext == "docx":
        doc = Document(io.BytesIO(content))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    elif ext == "pdf":
        text = extract_pdf_text(content)
    else:
        raise HTTPException(400, f"Unsupported file type: .{ext}")

    if not text.strip():
        raise HTTPException(400, "Could not extract text. PDF may be scanned/image-based.")

    return clean_extracted_text(text)

def extract_pdf_text(content: bytes) -> str:
    doc = pymupdf.open(stream=content, filetype="pdf")

    pages = []

    for page in doc:
        pages.append(page.get_text("text"))

    doc.close()

    pages = remove_headers(pages)
    pages = remove_footers(pages)
    pages = remove_page_numbers(pages)

    return "\n".join(pages)


@router.post("/predict", response_model=PredictionResponse)
def predict(request: ClassificationRequest):
    return _run_prediction(request.text, request.model_name, request.model_type, request.window_type)

@router.post("/extract-text")
async def extract_text_endpoint(file: UploadFile = File(...)):
    text = await extract_text_from_file(file)
    MAX_CHARS = 100000
    return {"text": text[:MAX_CHARS]}

@router.post("/predict-file", response_model=PredictionResponse)
async def predict_file(
    file: UploadFile = File(...),
    model_type: str = Form(...),
    model_name: str = Form(...),
    window_type: Literal["words", "chars"] = Form(...),
):
    text = await extract_text_from_file(file)

    MAX_CHARS = 100000
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]

    return _run_prediction(text, model_name, model_type, window_type)

def _run_prediction(text: str, model_name: str, model_type: str, window_type: str) -> dict:
    window_size, stride = get_window_config(text, window_type)

    if window_size is None:
        response = predict_text(text, model_name, model_type)
        return {
            "model": model_name,
            "window_type": window_type,
            "window_size": 0,
            "stride": 0,
            "results": [{
                "start": 0,
                "end": len(text),
                "score": response["confidence"],
                "label": response["label"],
                "gen_model": response["gen_model"],
                "features": response["features"],
            }]
        }

    window = build_window(window_type, window_size, stride, model_name, model_type)
    results = window.predict(text)

    return {
        "model": model_name,
        "window_type": window_type,
        "window_size": window_size,
        "stride": stride,
        "results": results,
    }