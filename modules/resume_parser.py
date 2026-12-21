"""Secure PDF and DOCX resume parser with automatic OCR fallback, section, and contact extraction.

Uses pdfplumber for text-based PDFs, pypdfium2 + Tesseract OCR (with optional EasyOCR fallback)
for scanned/image-based PDF pages, and python-docx for DOCX files.
Never executes uploaded files; validates file signature (magic bytes) before parsing.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pdfplumber
from docx import Document

from config import Config
from modules.text_preprocessing import clean_raw_text, normalize_for_ml

logger = logging.getLogger(__name__)

# Section header detection patterns (line-start anchored, case-insensitive)
SECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "summary": re.compile(
        r"^(?:professional\s+)?(?:summary|profile|objective|about\s+me|career\s+objective)\s*[:\-]?$",
        re.IGNORECASE,
    ),
    "skills": re.compile(
        r"^(?:technical\s+|core\s+|key\s+|programming\s+)?(?:skills|competencies|technologies|tech\s+stack|tools\s*(?:&|and)\s*technologies)\s*[:\-]?$",
        re.IGNORECASE,
    ),
    "experience": re.compile(
        r"^(?:work\s+|professional\s+|relevant\s+|industry\s+)?(?:experience|employment|career\s+history|internships?)\s*[:\-]?$",
        re.IGNORECASE,
    ),
    "projects": re.compile(
        r"^(?:academic\s+|personal\s+|key\s+|selected\s+|major\s+)?(?:projects?|capstone)\s*[:\-]?$",
        re.IGNORECASE,
    ),
    "education": re.compile(
        r"^(?:education|academic\s+background|academics|qualifications?)\s*[:\-]?$",
        re.IGNORECASE,
    ),
    "certifications": re.compile(
        r"^(?:certifications?|certificates?|licenses?\s*(?:&|and)\s*certifications?|courses?\s*(?:&|and)\s*certifications?|training)\s*[:\-]?$",
        re.IGNORECASE,
    ),
    "achievements": re.compile(
        r"^(?:achievements?|awards?|honors?|accomplishments?|publications?)\s*[:\-]?$",
        re.IGNORECASE,
    ),
}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?:(?:\+?\d{1,3}[\s\-\.])?(?:\(?\d{3,5}\)?[\s\-\.])?\d{3,5}[\s\-\.]\d{4})"
)
DEGREE_RE = re.compile(
    r"\b(?:B\.?\s?Tech|M\.?\s?Tech|B\.?\s?E\.?|M\.?\s?E\.?|B\.?\s?Sc|M\.?\s?Sc|"
    r"B\.?\s?C\.?\s?A|M\.?\s?C\.?\s?A|Bachelor(?:'s)?|Master(?:'s)?|Ph\.?\s?D\.?|"
    r"B\.?\s?S\.?|M\.?\s?S\.?|Diploma|Computer\s+Science|Computer\s+Engineering|"
    r"Information\s+Technology|Data\s+Science|Electronics)\b",
    re.IGNORECASE,
)


def validate_file_signature(file_path: str | Path, extension: str) -> tuple[bool, str]:
    """Validate that file content matches expected PDF or DOCX magic bytes."""
    path = Path(file_path)
    if not path.exists() or path.stat().st_size == 0:
        return False, "Uploaded file is empty."

    ext = extension.lower().lstrip(".")
    with path.open("rb") as fh:
        header = fh.read(8)

    if ext == "pdf":
        if not header.startswith(b"%PDF-"):
            return False, "Invalid PDF file signature."
        return True, "OK"

    if ext == "docx":
        if not header.startswith(b"PK\x03\x04"):
            return False, "Invalid DOCX archive signature."
        try:
            with zipfile.ZipFile(path, "r") as zf:
                names = set(zf.namelist())
                if "word/document.xml" not in names:
                    return False, "DOCX file is missing word/document.xml."
        except (zipfile.BadZipFile, zipfile.LargeZipFile):
            return False, "Corrupted or unsupported DOCX archive."
        return True, "OK"

    return False, f"Unsupported file extension: .{ext}"


_EASYOCR_READER = None


def _has_sufficient_text(text: str, min_chars: int | None = None, min_words: int = 8) -> bool:
    """Determine whether extracted text is meaningful rather than empty/watermark/noise."""
    if not text:
        return False
    threshold = Config.OCR_MIN_TEXT_CHARS if min_chars is None else min_chars
    cleaned = text.strip()
    if len(cleaned) < threshold:
        return False
    alpha_words = re.findall(r"[A-Za-z]{2,}", cleaned)
    return len(alpha_words) >= min_words


def _resolve_tesseract_cmd() -> str | None:
    """Locate the Tesseract OCR binary via config, PATH, or standard Windows install paths."""
    configured = (getattr(Config, "TESSERACT_CMD", "") or "").strip()
    if configured and Path(configured).exists():
        return configured

    on_path = shutil.which("tesseract")
    if on_path:
        return on_path

    candidates = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    ]
    local_app = os.getenv("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Programs" / "Tesseract-OCR" / "tesseract.exe")
        candidates.append(Path(local_app) / "Tesseract-OCR" / "tesseract.exe")

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def _get_easyocr_reader():
    """Lazily initialize EasyOCR only if explicitly installed and Tesseract is unavailable."""
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        import easyocr

        _EASYOCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _EASYOCR_READER


def _preprocess_image_for_ocr(image):
    """Apply lightweight grayscale + autocontrast + sharpening to boost OCR accuracy."""
    from PIL import ImageEnhance, ImageOps

    gray = image.convert("L")
    gray = ImageOps.autocontrast(gray)
    # Mild sharpen helps crisp up thin or slightly blurred resume fonts
    gray = ImageEnhance.Sharpness(gray).enhance(1.35)
    return gray


def _ocr_single_image(image, tesseract_cmd: str | None, lang: str) -> str:
    """Run OCR on a single PIL image using Tesseract (preferred) or optional EasyOCR."""
    processed = _preprocess_image_for_ocr(image)
    if tesseract_cmd:
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        return pytesseract.image_to_string(
            processed,
            lang=lang,
            config="--oem 3 --psm 3",
        ) or ""

    # Secondary fallback if EasyOCR happens to be installed
    import numpy as np

    reader = _get_easyocr_reader()
    results = reader.readtext(np.array(processed), detail=0, paragraph=True)
    return "\n".join(str(line) for line in results if str(line).strip())


def _is_ocr_available() -> tuple[bool, str]:
    """Check whether Tesseract OCR or EasyOCR is usable on this system."""
    tess_cmd = _resolve_tesseract_cmd()
    if tess_cmd:
        try:
            import pytesseract  # noqa: F401

            return True, f"tesseract:{tess_cmd}"
        except ImportError:
            pass
    try:
        import easyocr  # noqa: F401

        return True, "easyocr"
    except ImportError:
        return False, "none"


def extract_text_from_pdf_pages(file_path: str | Path) -> list[str]:
    """Extract text per page from a PDF using pdfplumber with cache flushing for large files."""
    page_texts: list[str] = []
    with pdfplumber.open(str(file_path)) as pdf:
        for page in pdf.pages:
            try:
                page_text = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
                page_texts.append(page_text.strip())
            finally:
                # Release pdfplumber's per-page object/layout cache so memory stays bounded on large PDFs
                if hasattr(page, "flush_cache"):
                    page.flush_cache()
    return page_texts


def extract_text_from_pdf(file_path: str | Path) -> str:
    """Extract text page-by-page from a PDF using pdfplumber with cache flushing for large files."""
    pages = extract_text_from_pdf_pages(file_path)
    return "\n\n".join(p for p in pages if p)


def extract_text_from_pdf_ocr(
    file_path: str | Path,
    page_indices: list[int] | None = None,
    dpi: int | None = None,
    lang: str | None = None,
) -> dict[int, str]:
    """Render selected (or all) PDF pages to images via pypdfium2 and run OCR page-by-page."""
    import pypdfium2 as pdfium

    render_dpi = int(dpi or Config.OCR_RENDER_DPI)
    ocr_lang = str(lang or Config.OCR_LANG)
    scale = render_dpi / 72.0

    tess_cmd = _resolve_tesseract_cmd()
    ocr_ok, backend = _is_ocr_available()
    if not ocr_ok:
        raise RuntimeError(
            "OCR fallback is unavailable because neither Tesseract OCR nor EasyOCR is installed."
        )
    logger.info("Running OCR fallback (%s) on %s at %d DPI", backend, Path(file_path).name, render_dpi)

    extracted: dict[int, str] = {}
    pdf_doc = pdfium.PdfDocument(str(file_path))
    try:
        total_pages = len(pdf_doc)
        targets = page_indices if page_indices is not None else list(range(total_pages))
        for idx in targets:
            if idx < 0 or idx >= total_pages:
                continue
            page = None
            bitmap = None
            pil_image = None
            try:
                page = pdf_doc[idx]
                bitmap = page.render(scale=scale)
                pil_image = bitmap.to_pil()
                text = _ocr_single_image(pil_image, tess_cmd if backend.startswith("tesseract") else None, ocr_lang)
                extracted[idx] = text.strip()
            finally:
                if pil_image is not None:
                    pil_image.close()
                if bitmap is not None and hasattr(bitmap, "close"):
                    bitmap.close()
                if page is not None and hasattr(page, "close"):
                    page.close()
    finally:
        pdf_doc.close()

    return extracted


def _extract_pdf_with_ocr_fallback(file_path: str | Path) -> tuple[str, str]:
    """Extract PDF text with pdfplumber and automatically apply OCR fallback for scanned pages.

    Returns (raw_text, extraction_method) where extraction_method is one of:
    'pdfplumber', 'ocr', or 'pdfplumber+ocr'.
    """
    pdfplumber_error: Exception | None = None
    page_texts: list[str] = []

    try:
        page_texts = extract_text_from_pdf_pages(file_path)
    except MemoryError:
        raise
    except Exception as exc:
        pdfplumber_error = exc
        logger.warning("pdfplumber failed on %s (%s); attempting full OCR fallback.", file_path, exc)

    combined_native = clean_raw_text("\n\n".join(p for p in page_texts if p))
    native_is_sufficient = _has_sufficient_text(combined_native)

    # Identify pages with virtually no extractable text (likely scanned images inside hybrid PDFs)
    sparse_pages = [
        idx for idx, txt in enumerate(page_texts)
        if not _has_sufficient_text(clean_raw_text(txt), min_chars=40, min_words=4)
    ]

    # Fast path: native text extraction succeeded cleanly on every page
    if pdfplumber_error is None and native_is_sufficient and not sparse_pages:
        return combined_native, "pdfplumber"

    # Decide whether OCR fallback should run
    need_ocr = (
        pdfplumber_error is not None
        or not native_is_sufficient
        or bool(sparse_pages)
    )
    if not need_ocr or not getattr(Config, "OCR_ENABLED", True):
        return combined_native, "pdfplumber"

    ocr_ok, _ = _is_ocr_available()
    if not ocr_ok:
        if native_is_sufficient:
            logger.warning(
                "Some pages in %s look scanned, but OCR engine is unavailable; using native text.",
                file_path,
            )
            return combined_native, "pdfplumber"
        raise ValueError(
            "Unable to extract text from this PDF because it appears to be scanned/image-based "
            "and no OCR engine (Tesseract OCR or EasyOCR) is currently installed on the server."
        )

    # Run OCR on sparse pages only (hybrid PDF) or all pages (pure scanned / failed pdfplumber)
    target_indices = None if (pdfplumber_error is not None or not page_texts or not native_is_sufficient) else sparse_pages
    try:
        ocr_map = extract_text_from_pdf_ocr(file_path, page_indices=target_indices)
    except MemoryError:
        raise
    except Exception as exc:
        logger.exception("OCR fallback failed on %s: %s", file_path, exc)
        if native_is_sufficient:
            return combined_native, "pdfplumber"
        raise ValueError(
            "Could not extract readable text from this PDF using either standard parsing (pdfplumber) "
            f"or OCR fallback ({exc}). Please ensure the scan is clear and not password-protected, "
            "or upload a text-based PDF/DOCX resume."
        ) from exc

    if target_indices is None:
        # Pure OCR replacement (compare against any tiny native text just in case)
        combined_ocr = clean_raw_text("\n\n".join(ocr_map[i] for i in sorted(ocr_map) if ocr_map[i]))
        if _has_sufficient_text(combined_ocr, min_chars=30, min_words=5) or len(combined_ocr) > len(combined_native):
            return combined_ocr, "ocr"
        return combined_native, "pdfplumber"

    # Hybrid merge: preserve native text on digital pages and fill scanned pages with OCR
    merged_pages: list[str] = []
    ocr_used_any = False
    for idx, native_txt in enumerate(page_texts):
        ocr_txt = ocr_map.get(idx, "")
        if idx in ocr_map and len(ocr_txt.strip()) > len(native_txt.strip()):
            merged_pages.append(ocr_txt)
            ocr_used_any = True
        elif native_txt:
            merged_pages.append(native_txt)

    merged_text = clean_raw_text("\n\n".join(p for p in merged_pages if p))
    method = "pdfplumber+ocr" if ocr_used_any else "pdfplumber"
    return merged_text, method


def extract_text_from_docx(file_path: str | Path) -> str:
    """Extract text from paragraphs and tables of a DOCX document using python-docx."""
    doc = Document(str(file_path))
    parts: list[str] = []

    for para in doc.paragraphs:
        if para.text and para.text.strip():
            parts.append(para.text.strip())

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                # Deduplicate adjacent merged cell values
                deduped = [cells[0]] + [c for i, c in enumerate(cells[1:], 1) if c != cells[i - 1]]
                parts.append(" | ".join(deduped))

    return "\n".join(parts)


def extract_contact_info(text: str) -> dict[str, str | None]:
    """Extract candidate name, email, and phone from top lines / full text."""
    emails = EMAIL_RE.findall(text)
    email = emails[0] if emails else None

    phone_match = None
    for match in PHONE_RE.findall(text):
        digits = re.sub(r"\D", "", match)
        if 10 <= len(digits) <= 13:
            phone_match = match.strip()
            break

    # Heuristic name detection from first 6 non-empty lines
    name: str | None = None
    bad_name_words = {
        "resume", "curriculum", "vitae", "cv", "profile", "summary",
        "objective", "contact", "email", "phone", "mobile", "address",
        "skills", "education", "experience", "projects", "linkedin", "github",
    }
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    for line in lines[:8]:
        cleaned_line = re.sub(r"\|.*", "", line).strip()
        if "@" in cleaned_line or re.search(r"\d", cleaned_line):
            continue
        words = cleaned_line.split()
        if 2 <= len(words) <= 4:
            lower_words = {w.lower().strip(":,.") for w in words}
            if lower_words & bad_name_words:
                continue
            if all(re.match(r"^[A-Za-z][A-Za-z.\-']*$", w) for w in words):
                name = " ".join(w.title() if w.isupper() else w for w in words)
                break

    return {
        "candidate_name": name,
        "candidate_email": email,
        "candidate_phone": phone_match,
    }


def split_into_sections(text: str) -> dict[str, str]:
    """Segment cleaned resume text into logical sections."""
    sections: dict[str, list[str]] = {
        "header": [],
        "summary": [],
        "skills": [],
        "experience": [],
        "projects": [],
        "education": [],
        "certifications": [],
        "achievements": [],
    }
    current = "header"

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        # Only treat reasonably short lines as section headers
        if len(line) <= 55:
            matched_section = None
            for sec_name, pattern in SECTION_PATTERNS.items():
                if pattern.match(line):
                    matched_section = sec_name
                    break
            if matched_section:
                current = matched_section
                continue
        sections[current].append(line)

    result = {k: "\n".join(v).strip() for k, v in sections.items()}

    # If no explicit education header detected, capture degree lines as fallback
    if not result["education"]:
        edu_lines = [ln for ln in text.split("\n") if DEGREE_RE.search(ln)]
        if edu_lines:
            result["education"] = "\n".join(edu_lines[:6])

    return result


def parse_resume(file_path: str | Path, file_type: str) -> dict[str, Any]:
    """Validate, parse, clean, and extract structured metadata from a PDF/DOCX resume."""
    ext = file_type.lower().lstrip(".")
    valid, reason = validate_file_signature(file_path, ext)
    if not valid:
        raise ValueError(reason)

    extraction_method = ext
    if ext == "pdf":
        raw_text, extraction_method = _extract_pdf_with_ocr_fallback(file_path)
    elif ext == "docx":
        raw_text = clean_raw_text(extract_text_from_docx(file_path))
        extraction_method = "docx"
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    if not _has_sufficient_text(raw_text, min_chars=30, min_words=5):
        if ext == "pdf":
            raise ValueError(
                "Could not extract sufficient readable text from this PDF even after attempting OCR fallback. "
                "Please ensure the document is clear, legible, and not password-protected, or upload a text-based PDF/DOCX resume."
            )
        raise ValueError(
            "Could not extract sufficient text from this DOCX file. "
            "Please upload a resume containing selectable text."
        )

    contact = extract_contact_info(raw_text)
    sections = split_into_sections(raw_text)
    cleaned_ml_text = normalize_for_ml(raw_text, use_spacy=False)

    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned_ml_text,
        "extraction_method": extraction_method,
        "candidate_name": contact["candidate_name"],
        "candidate_email": contact["candidate_email"],
        "candidate_phone": contact["candidate_phone"],
        "sections": sections,
        "education_summary": sections.get("education", "")[:2000],
        "experience_summary": sections.get("experience", "")[:3500],
        "projects_summary": sections.get("projects", "")[:3000],
        "certifications_summary": sections.get("certifications", "")[:2000],
        "word_count": len(raw_text.split()),
    }
