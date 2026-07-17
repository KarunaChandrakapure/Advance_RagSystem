import hashlib
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import fitz
import pdfplumber
from paddleocr import PaddleOCR

from rag.config import (
    OCR_DEVICE,
    OCR_DPI,
    OCR_ENABLED,
    OCR_MAX_PAGES_PER_DOCUMENT,
    OCR_MIN_TEXT_CHARS,
)
from rag.logging_config import logger
from rag.text_cleaning import clean_document_pages


_paddle_ocr: Optional[PaddleOCR] = None

# Conservative table detection. It avoids calling pdfplumber.extract_tables()
# on every page, which is one of the most expensive operations in ingestion.
TABLE_KEYWORDS = (
    "table ",
    "column",
    "row",
    "quantity",
    "description",
    "amount",
    "total",
    "price",
    "date",
    "status",
)


def resolve_pdf_paths(input_paths: Iterable[Any]) -> List[Path]:
    """Resolve PDF files from a collection of files and directories."""
    pdf_paths: List[Path] = []

    for input_path in input_paths:
        path = Path(input_path)

        if path.is_file() and path.suffix.lower() == ".pdf":
            pdf_paths.append(path.resolve())
        elif path.is_dir():
            pdf_paths.extend(
                candidate.resolve()
                for candidate in path.glob("*.pdf")
                if candidate.is_file()
            )

    return sorted(set(pdf_paths))


def calculate_file_hash(file_path: Any) -> str:
    """Calculate a stable SHA-256 hash for index freshness checks."""
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def create_document_id(file_path: Any, file_hash: str) -> str:
    return f"{Path(file_path).stem}-{file_hash[:12]}"


def clean_text(text: Optional[str]) -> str:
    """Normalize extracted text without destroying useful line boundaries."""
    if not text:
        return ""

    text = text.replace("<EOS>", " ")
    text = text.replace("<pad>", " ")

    # Join words split by line wrapping: position-\nwise -> position-wise
    text = re.sub(r"-\s*\n\s*", "-", text)

    # Normalize horizontal whitespace while preserving line breaks.
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def is_formula_like(line: str) -> bool:
    line = line.strip()

    if not line or len(line) > 160:
        return False

    word_count = len(re.findall(r"[A-Za-z]{3,}", line))
    if word_count > 8:
        return False

    math_symbols = set("=+-*/^()[]{}<>|")
    symbol_count = sum(1 for char in line if char in math_symbols)
    digit_count = sum(1 for char in line if char.isdigit())
    has_equals = "=" in line
    has_variable = bool(re.search(r"\b[A-Za-z][A-Za-z0-9_]*\b", line))

    if has_equals and has_variable:
        return True
    if symbol_count >= 2 and has_variable:
        return True
    if digit_count >= 1 and symbol_count >= 1 and has_variable:
        return True

    return False


def normalize_stack_fractions(text: str) -> str:
    """Reserved hook for future stacked-fraction normalization."""
    return text


def extract_formula_blocks(text: str) -> str:
    """Extract contiguous formula-like lines as tagged blocks."""
    formula_blocks: List[List[str]] = []
    current_block: List[str] = []

    for line in text.splitlines():
        stripped = line.strip()

        if not stripped:
            if current_block:
                formula_blocks.append(current_block)
                current_block = []
            continue

        if is_formula_like(stripped):
            current_block.append(stripped)
        elif current_block:
            formula_blocks.append(current_block)
            current_block = []

    if current_block:
        formula_blocks.append(current_block)

    return "\n\n".join(
        f"[FORMULA BLOCK {block_number}]\n"
        + "\n".join(block)
        + f"\n[/FORMULA BLOCK {block_number}]"
        for block_number, block in enumerate(formula_blocks, start=1)
    )


def extract_tables_from_page(page: Any) -> str:
    """Extract tables from a pdfplumber page and serialize them as text."""
    table_blocks: List[str] = []

    try:
        tables = page.extract_tables() or []
    except Exception:
        logger.exception("Table extraction failed; continuing without tables")
        return ""

    for table_number, table in enumerate(tables, start=1):
        rows: List[str] = []

        for row in table or []:
            clean_row = [clean_text(cell) if cell else "" for cell in row]
            rows.append(" | ".join(clean_row))

        if rows:
            table_blocks.append(
                f"[TABLE {table_number}]\n"
                + "\n".join(rows)
                + f"\n[/TABLE {table_number}]"
            )

    return "\n\n".join(table_blocks)


def page_might_have_table(
    page_text: str,
    drawing_count: int,
    image_count: int,
) -> bool:
    """
    Fast heuristic used before expensive table extraction.

    Vector-heavy pages and pages with common tabular words are candidates.
    Image-only pages are left to OCR rather than pdfplumber table extraction.
    """
    if image_count > 0 and not page_text.strip():
        return False

    lowered = page_text.lower()

    if drawing_count >= 6:
        return True

    keyword_hits = sum(keyword in lowered for keyword in TABLE_KEYWORDS)
    pipe_or_spacing_hint = " | " in page_text or bool(re.search(r"\S\s{3,}\S", page_text))

    return keyword_hits >= 2 or pipe_or_spacing_hint


def build_visual_notes(image_count: int, drawing_count: int) -> str:
    notes: List[str] = []

    if image_count:
        notes.append(f"[IMAGE CONTENT] Page contains {image_count} image(s).")

    if drawing_count:
        notes.append(
            "[GRAPH OR DIAGRAM CONTENT] "
            f"Page contains {drawing_count} vector drawing object(s), "
            "possibly charts, plots, diagrams, or formula graphics."
        )

    return "\n".join(notes)


def detect_visual_content(pdf_path: Any, page_index: int) -> str:
    """Compatibility helper for external callers."""
    with fitz.open(str(pdf_path)) as doc:
        page = doc[page_index]
        return build_visual_notes(
            image_count=len(page.get_images(full=True)),
            drawing_count=len(page.get_drawings()),
        )


def get_visual_metadata(pdf_path: Any, page_index: int) -> Dict[str, int]:
    """Compatibility helper for external callers."""
    with fitz.open(str(pdf_path)) as doc:
        page = doc[page_index]
        return {
            "image_count": len(page.get_images(full=True)),
            "drawing_count": len(page.get_drawings()),
        }


def get_paddle_ocr() -> PaddleOCR:
    """Load PaddleOCR once and reuse the model for all OCR pages."""
    global _paddle_ocr

    if _paddle_ocr is None:
        logger.info("Loading PaddleOCR on device=%s", OCR_DEVICE)
        _paddle_ocr = PaddleOCR(
            lang="en",
            # These classifiers add model loading and inference time.
            # Most born-digital PDFs are already upright.
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device=OCR_DEVICE,
        )

    return _paddle_ocr


def get_box_position(box: Any) -> Tuple[float, float]:
    box = box.tolist() if hasattr(box, "tolist") else box

    if (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(isinstance(value, (int, float)) for value in box)
    ):
        return float(box[0]), float(box[1])

    xs = [float(point[0]) for point in box]
    ys = [float(point[1]) for point in box]
    return min(xs), min(ys)


def extract_text_from_paddle_results(
    result: Any,
    min_score: float = 0.45,
) -> Dict[str, Any]:
    lines: List[str] = []
    confidence_scores: List[float] = []

    for res in result or []:
        data = getattr(res, "json", res)
        if callable(data):
            data = data()

        if isinstance(data, dict):
            data = data.get("res", data)

        texts = data.get("rec_texts", []) if isinstance(data, dict) else []
        scores = data.get("rec_scores", []) if isinstance(data, dict) else []
        boxes = data.get("rec_boxes", []) if isinstance(data, dict) else []

        items: List[Tuple[int, float, str, float]] = []

        for index, text in enumerate(texts):
            text = str(text).strip()
            if not text:
                continue

            score = float(scores[index]) if index < len(scores) else 1.0
            if score < min_score:
                continue

            if index < len(boxes):
                x, y = get_box_position(boxes[index])
            else:
                x, y = 0.0, float(index)

            # Group nearby OCR boxes into approximate text rows.
            items.append((int(y // 10), x, text, score))

        for _, _, text, score in sorted(items):
            lines.append(text)
            confidence_scores.append(score)

    avg_confidence = (
        sum(confidence_scores) / len(confidence_scores)
        if confidence_scores
        else None
    )

    return {
        "text": "\n".join(lines),
        "ocr_confidence": avg_confidence,
        "ocr_line_count": len(lines),
    }


def ocr_fitz_page_with_paddle(
    fitz_page: Any,
    dpi: int = OCR_DPI,
) -> Dict[str, Any]:
    """
    OCR an already-open PyMuPDF page.

    The page's parent document remains open in read_text_from_pdf(), avoiding
    repeated fitz.open() calls. A temporary PNG is retained for compatibility
    across PaddleOCR versions.
    """
    scale = max(float(dpi), 72.0) / 72.0
    pix = fitz_page.get_pixmap(
        matrix=fitz.Matrix(scale, scale),
        alpha=False,
    )

    image_path: Optional[str] = None

    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
            image_path = temp_file.name

        pix.save(image_path)
        result = get_paddle_ocr().predict(image_path)
        return extract_text_from_paddle_results(result)
    finally:
        if image_path:
            Path(image_path).unlink(missing_ok=True)


def ocr_pdf_page_with_paddle(
    pdf_path: Any,
    page_index: int,
    dpi: int = OCR_DPI,
) -> Dict[str, Any]:
    """Compatibility wrapper for callers that provide a path and page index."""
    with fitz.open(str(pdf_path)) as doc:
        return ocr_fitz_page_with_paddle(doc[page_index], dpi=dpi)


def should_run_ocr(
    cleaned_page_text: str,
    image_count: int,
) -> bool:
    """
    OCR only low-text pages that contain raster content.

    This avoids wasting OCR on short title pages, separators, and blank pages.
    """
    if not OCR_ENABLED:
        return False

    if len(cleaned_page_text) >= OCR_MIN_TEXT_CHARS:
        return False

    return image_count > 0


def read_documents_from_paths(input_paths: Iterable[Any]) -> List[Dict[str, Any]]:
    all_documents: List[Dict[str, Any]] = []
    pdf_paths = resolve_pdf_paths(input_paths)

    for pdf_path in pdf_paths:
        all_documents.extend(read_text_from_pdf(pdf_path))

    return all_documents


def read_text_from_pdf(pdf_path: Any) -> List[Dict[str, Any]]:
    """
    Extract page-level content from one PDF.

    Optimizations:
    - Open pdfplumber and PyMuPDF only once per document.
    - Extract visual metadata only once per page.
    - OCR only low-text raster pages.
    - Load PaddleOCR only if an OCR page is actually encountered.
    - Skip expensive table extraction unless a page looks tabular.
    - Disable orientation models by default.
    """
    pdf_path = Path(pdf_path)
    file_hash = calculate_file_hash(pdf_path)
    document_id = create_document_id(pdf_path, file_hash)

    documents: List[Dict[str, Any]] = []
    ocr_attempted_pages = 0

    logger.info("Reading PDF: %s", pdf_path)

    with pdfplumber.open(str(pdf_path)) as plumber_pdf, fitz.open(
        str(pdf_path)
    ) as fitz_pdf:
        total_pages = len(plumber_pdf.pages)

        if total_pages != len(fitz_pdf):
            logger.warning(
                "Page-count mismatch for %s: pdfplumber=%d, pymupdf=%d",
                pdf_path,
                total_pages,
                len(fitz_pdf),
            )

        page_limit = min(total_pages, len(fitz_pdf))

        for page_index in range(page_limit):
            page_number = page_index + 1
            plumber_page = plumber_pdf.pages[page_index]
            fitz_page = fitz_pdf[page_index]

            # layout=False is substantially faster and is normally better for RAG.
            page_text = plumber_page.extract_text(layout=False) or ""
            cleaned_page_text = clean_text(page_text)

            # Compute visual metadata once for this page.
            image_count = len(fitz_page.get_images(full=True))
            drawing_count = len(fitz_page.get_drawings())
            has_visual_content = image_count > 0 or drawing_count > 0
            has_enough_text = len(cleaned_page_text) >= OCR_MIN_TEXT_CHARS

            if has_enough_text and has_visual_content:
                page_type = "mixed_text_visual"
            elif has_enough_text:
                page_type = "text_pdf"
            elif has_visual_content:
                page_type = "scanned_or_visual_pdf"
            else:
                page_type = "low_text_pdf"

            ocr_result: Dict[str, Any] = {
                "text": "",
                "ocr_confidence": None,
                "ocr_line_count": 0,
                "ocr_error": None,
            }

            extraction_method = "pdf_text"
            ocr_used = False
            ocr_needed = should_run_ocr(cleaned_page_text, image_count)
            ocr_attempted = False
            ocr_skipped_reason: Optional[str] = None

            if len(cleaned_page_text) < OCR_MIN_TEXT_CHARS:
                if not OCR_ENABLED:
                    ocr_skipped_reason = "ocr_disabled"
                elif image_count == 0:
                    ocr_skipped_reason = "no_raster_content"
                elif ocr_attempted_pages >= OCR_MAX_PAGES_PER_DOCUMENT:
                    ocr_skipped_reason = "ocr_page_budget_exceeded"
                else:
                    ocr_attempted = True
                    ocr_used = True
                    ocr_attempted_pages += 1

            if ocr_attempted:
                try:
                    logger.info(
                        "OCR page %d/%d: %s",
                        page_number,
                        total_pages,
                        pdf_path.name,
                    )
                    ocr_result = ocr_fitz_page_with_paddle(fitz_page)
                    ocr_result["ocr_error"] = None
                except Exception as error:
                    logger.exception(
                        "OCR failed for %s page %d; using available PDF text",
                        pdf_path,
                        page_number,
                    )
                    ocr_result = {
                        "text": "",
                        "ocr_confidence": None,
                        "ocr_line_count": 0,
                        "ocr_error": str(error),
                    }

                if ocr_result.get("text", "").strip():
                    extraction_method = "paddle_ocr"
                else:
                    extraction_method = "pdf_text_low_content"
            elif len(cleaned_page_text) < OCR_MIN_TEXT_CHARS:
                extraction_method = "pdf_text_low_content"

            ocr_text = ocr_result.get("text", "") or ""
            primary_text = ocr_text if ocr_text.strip() else page_text

            formula_blocks = extract_formula_blocks(primary_text)

            # Avoid expensive table extraction unless the page has table signals.
            if page_might_have_table(
                primary_text,
                drawing_count=drawing_count,
                image_count=image_count,
            ):
                table_text = extract_tables_from_page(plumber_page)
            else:
                table_text = ""

            visual_notes = build_visual_notes(image_count, drawing_count)
            table_count = table_text.count("[TABLE ")

            combined_text = "\n\n".join(
                part
                for part in (
                    primary_text,
                    formula_blocks,
                    table_text,
                    visual_notes,
                )
                if part and part.strip()
            )
            combined_text = clean_text(combined_text)

            documents.append(
                {
                    "document_id": document_id,
                    "file_hash": file_hash,
                    "file_name": pdf_path.name,
                    "source": str(pdf_path),
                    "page": page_number,
                    "total_pages": total_pages,
                    "text": combined_text,
                    "page_type": page_type,
                    "extraction_method": extraction_method,
                    "pdf_text_chars": len(cleaned_page_text),
                    "ocr_needed": ocr_needed,
                    "ocr_used": ocr_used,
                    "ocr_attempted": ocr_attempted,
                    "ocr_skipped_reason": ocr_skipped_reason,
                    "ocr_text_chars": len(ocr_text),
                    "ocr_confidence": ocr_result.get("ocr_confidence"),
                    "ocr_line_count": ocr_result.get("ocr_line_count", 0),
                    "ocr_error": ocr_result.get("ocr_error"),
                    "table_count": table_count,
                    "table_text": table_text,
                    "image_count": image_count,
                    "drawing_count": drawing_count,
                    "visual_notes": visual_notes,
                }
            )

    logger.info(
        "Finished PDF: %s | pages=%d | OCR attempted=%d",
        pdf_path.name,
        len(documents),
        ocr_attempted_pages,
    )

    return clean_document_pages(documents)