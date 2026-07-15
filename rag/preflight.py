import json
import hashlib
import re
from pathlib import Path

import fitz
import pdfplumber

from rag.config import (
    OCR_ENABLED,
    OCR_MAX_PAGES_PER_DOCUMENT,
    OCR_MIN_TEXT_CHARS,
    PDF_INPUT_PATHS,
)


def file_hash(path):
    sha256 = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)
    return sha256.hexdigest()


def resolve_pdf_paths(input_paths=PDF_INPUT_PATHS):
    pdf_paths = []

    for input_path in input_paths:
        path = Path(input_path)
        if path.is_file() and path.suffix.lower() == ".pdf":
            pdf_paths.append(path)
        elif path.is_dir():
            pdf_paths.extend(sorted(path.glob("*.pdf")))

    return sorted(set(pdf_paths), key=lambda item: str(item))


def normalize_text(text):
    return re.sub(r"\s+", " ", text or "").strip()


def classify_page(text_chars, image_count, drawing_count):
    has_text = text_chars >= OCR_MIN_TEXT_CHARS
    has_visual_content = image_count > 0 or drawing_count > 0

    if has_text and has_visual_content:
        return "mixed_text_visual"
    if has_text:
        return "text_pdf"
    if has_visual_content:
        return "scanned_or_visual_pdf"
    return "low_text_pdf"


def analyze_pdf(path, include_pages=False):
    path = Path(path)
    pages = []

    with pdfplumber.open(str(path)) as pdf, fitz.open(str(path)) as fitz_doc:
        for page_index, page in enumerate(pdf.pages):
            page_text = normalize_text(page.extract_text(layout=True) or "")
            fitz_page = fitz_doc[page_index]
            image_count = len(fitz_page.get_images(full=True))
            drawing_count = len(fitz_page.get_drawings())
            text_chars = len(page_text)
            would_need_ocr = text_chars < OCR_MIN_TEXT_CHARS
            page_type = classify_page(text_chars, image_count, drawing_count)

            page_record = {
                "page": page_index + 1,
                "text_chars": text_chars,
                "image_count": image_count,
                "drawing_count": drawing_count,
                "page_type": page_type,
                "would_need_ocr": would_need_ocr,
            }

            if include_pages:
                pages.append(page_record)
            else:
                pages.append(
                    {
                        "page_type": page_type,
                        "would_need_ocr": would_need_ocr,
                        "text_chars": text_chars,
                        "image_count": image_count,
                        "drawing_count": drawing_count,
                    }
                )

    total_pages = len(pages)
    ocr_candidate_pages = sum(1 for page in pages if page["would_need_ocr"])
    text_pages = sum(1 for page in pages if page["text_chars"] >= OCR_MIN_TEXT_CHARS)
    visual_pages = sum(
        1
        for page in pages
        if page["image_count"] > 0 or page["drawing_count"] > 0
    )
    total_text_chars = sum(page["text_chars"] for page in pages)
    page_type_counts = {}

    for page in pages:
        page_type_counts[page["page_type"]] = page_type_counts.get(page["page_type"], 0) + 1

    ocr_pages_allowed = min(
        ocr_candidate_pages,
        OCR_MAX_PAGES_PER_DOCUMENT if OCR_ENABLED else 0,
    )
    ocr_pages_skipped_by_budget = max(ocr_candidate_pages - ocr_pages_allowed, 0)

    result = {
        "source": str(path),
        "file_name": path.name,
        "file_hash": file_hash(path),
        "file_size": path.stat().st_size,
        "total_pages": total_pages,
        "text_pages": text_pages,
        "visual_pages": visual_pages,
        "ocr_candidate_pages": ocr_candidate_pages,
        "ocr_enabled": OCR_ENABLED,
        "ocr_page_budget": OCR_MAX_PAGES_PER_DOCUMENT,
        "ocr_pages_allowed": ocr_pages_allowed,
        "ocr_pages_skipped_by_budget": ocr_pages_skipped_by_budget,
        "total_text_chars": total_text_chars,
        "average_text_chars_per_page": round(total_text_chars / total_pages, 2)
        if total_pages
        else 0,
        "page_type_counts": page_type_counts,
        "risk_level": "ok",
        "warnings": [],
    }

    if ocr_candidate_pages and not OCR_ENABLED:
        result["risk_level"] = "warning"
        result["warnings"].append("OCR candidates exist but OCR is disabled.")

    if ocr_pages_skipped_by_budget:
        result["risk_level"] = "warning"
        result["warnings"].append(
            "OCR candidate pages exceed RAG_OCR_MAX_PAGES_PER_DOCUMENT."
        )

    if ocr_candidate_pages == total_pages and total_pages > OCR_MAX_PAGES_PER_DOCUMENT:
        result["risk_level"] = "high"
        result["warnings"].append("Document appears OCR-heavy.")

    if include_pages:
        result["pages"] = pages

    return result


def analyze_corpus(input_paths=PDF_INPUT_PATHS, include_pages=False):
    pdfs = [
        analyze_pdf(path, include_pages=include_pages)
        for path in resolve_pdf_paths(input_paths)
    ]
    total_pages = sum(pdf["total_pages"] for pdf in pdfs)
    total_ocr_candidates = sum(pdf["ocr_candidate_pages"] for pdf in pdfs)
    total_budget_skips = sum(pdf["ocr_pages_skipped_by_budget"] for pdf in pdfs)
    high_risk_documents = [
        pdf["file_name"]
        for pdf in pdfs
        if pdf["risk_level"] == "high"
    ]

    status = "ok"
    if total_budget_skips or high_risk_documents:
        status = "warning"

    return {
        "status": status,
        "pdf_count": len(pdfs),
        "total_pages": total_pages,
        "total_ocr_candidate_pages": total_ocr_candidates,
        "total_ocr_pages_skipped_by_budget": total_budget_skips,
        "high_risk_documents": high_risk_documents,
        "ocr_enabled": OCR_ENABLED,
        "ocr_page_budget": OCR_MAX_PAGES_PER_DOCUMENT,
        "pdfs": pdfs,
    }


def preflight_to_json(report):
    return json.dumps(report, indent=2, ensure_ascii=False)
