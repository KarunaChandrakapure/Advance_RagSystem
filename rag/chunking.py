import json
import re

from rag.config import (
    CHILD_CHUNKS_PATH,
    CHILD_CHUNK_TOKENS,
    CHUNKS_DEBUG_PATH,
    MIN_CHILD_CHUNK_TOKENS,
    PARENT_SECTIONS_PATH,
)


HEADING_PATTERN = re.compile(
    r"^(\d+(?:\.\d+)*)\s+([A-Z][A-Za-z0-9 ,:;()\-\/]+)$"
)


def count_tokens(text):
    return len(re.findall(r"\w+|[^\w\s]", text or ""))


def parse_heading(line):
    match = HEADING_PATTERN.match(line.strip())

    if not match:
        return None

    number = match.group(1)
    title = match.group(2)

    return {
        "number": number,
        "title": title,
        "level": number.count(".") + 1,
        "text": line.strip(),
    }


def is_section_heading(line):
    return parse_heading(line) is not None


def update_heading_stack(heading_stack, heading):
    level = heading["level"]

    while heading_stack and heading_stack[-1]["level"] >= level:
        heading_stack.pop()

    heading_stack.append(heading)
    return heading_stack


def get_section_path(heading_stack):
    return " > ".join(item["text"] for item in heading_stack)


def start_parent_section(doc, heading, section_path):
    heading_key = heading["number"].replace(".", "_") if heading else "start"

    return {
        "parent_id": f"{doc.get('document_id')}-parent-{doc['page']}-{heading_key}",
        "document_id": doc.get("document_id"),
        "file_hash": doc.get("file_hash"),
        "file_name": doc.get("file_name"),
        "source": doc.get("source"),
        "heading": heading["text"] if heading else "Document start",
        "section_path": section_path or "Document start",
        "page_start": doc["page"],
        "page_end": doc["page"],
        "text": "",
        "text_segments": [],
        "extraction_methods": {doc.get("extraction_method")},
        "page_types": {doc.get("page_type")},
        "table_count": doc.get("table_count", 0),
        "image_count": doc.get("image_count", 0),
        "drawing_count": doc.get("drawing_count", 0),
        "ocr_error_count": 1 if doc.get("ocr_error") else 0,
        "ocr_skipped_count": 1 if doc.get("ocr_skipped_reason") else 0,
        "seen_pages": {doc["page"]},
    }


def append_parent_text(section, text, page):
    text = (text or "").strip()
    if not text:
        return

    section["text"] += ("\n" if section["text"] else "") + text
    section["text_segments"].append({"page": page, "text": text})


def update_parent_metadata(section, doc):
    section["page_end"] = doc["page"]
    section["extraction_methods"].add(doc.get("extraction_method"))
    section["page_types"].add(doc.get("page_type"))

    if doc["page"] in section["seen_pages"]:
        return

    section["seen_pages"].add(doc["page"])
    section["table_count"] += doc.get("table_count", 0)
    section["image_count"] += doc.get("image_count", 0)
    section["drawing_count"] += doc.get("drawing_count", 0)
    if doc.get("ocr_error"):
        section["ocr_error_count"] += 1
    if doc.get("ocr_skipped_reason"):
        section["ocr_skipped_count"] += 1


def get_adaptive_overlap(token_count):
    if token_count <= 150:
        return 25

    if token_count <= 350:
        return 50

    return 80


def split_text_by_tokens(text, max_tokens):
    words = text.split()

    if len(words) <= max_tokens:
        return [text]

    chunks = []
    overlap = min(get_adaptive_overlap(len(words)), max_tokens - 1)
    step = max_tokens - overlap
    start = 0

    while start < len(words):
        end = start + max_tokens
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break

        start += step

    return chunks


def build_parent_sections(documents):
    parent_sections = []
    current_section = None
    heading_stack = []
    current_document_id = None

    for doc in documents:
        document_id = doc.get("document_id")

        if current_document_id != document_id:
            if current_section:
                parent_sections.append(current_section)
                current_section = None

            heading_stack = []
            current_document_id = document_id

        for line in doc.get("text", "").splitlines():
            line = line.strip()

            if not line:
                continue

            heading = parse_heading(line)

            if heading:
                if current_section:
                    parent_sections.append(current_section)

                heading_stack = update_heading_stack(heading_stack, heading)
                section_path = get_section_path(heading_stack)
                current_section = start_parent_section(doc, heading, section_path)
                append_parent_text(current_section, line, doc["page"])
                continue

            if current_section is None:
                current_section = start_parent_section(
                    doc,
                    heading=None,
                    section_path="Document start",
                )

            append_parent_text(current_section, line, doc["page"])
            update_parent_metadata(current_section, doc)

    if current_section:
        parent_sections.append(current_section)

    return parent_sections


def split_page_segments_by_tokens(text_segments, max_tokens):
    """Split text while retaining the page associated with every word."""
    word_records = []
    for segment in text_segments:
        word_records.extend(
            (word, segment["page"])
            for word in segment.get("text", "").split()
        )

    if not word_records:
        return []

    if len(word_records) <= max_tokens:
        pages = [page for _, page in word_records]
        return [{
            "text": " ".join(word for word, _ in word_records),
            "page_start": min(pages),
            "page_end": max(pages),
        }]

    chunks = []
    overlap = min(get_adaptive_overlap(len(word_records)), max_tokens - 1)
    step = max_tokens - overlap
    start = 0

    while start < len(word_records):
        records = word_records[start : start + max_tokens]
        pages = [page for _, page in records]
        chunks.append({
            "text": " ".join(word for word, _ in records),
            "page_start": min(pages),
            "page_end": max(pages),
        })
        if start + max_tokens >= len(word_records):
            break
        start += step

    return chunks


def build_child_chunks(parent_sections):
    child_chunks = []

    for parent in parent_sections:
        parent_text = parent["text"].strip()

        if not parent_text:
            continue

        child_records = split_page_segments_by_tokens(
            parent.get("text_segments") or [
                {"page": parent["page_start"], "text": parent_text}
            ],
            CHILD_CHUNK_TOKENS,
        )
        parent_token_count = count_tokens(parent_text)
        extraction_methods = sorted(
            method for method in parent["extraction_methods"] if method
        )
        page_types = sorted(page_type for page_type in parent["page_types"] if page_type)

        for child_index, child_record in enumerate(child_records, start=1):
            child_text = child_record["text"]
            token_count = count_tokens(child_text)

            if token_count < MIN_CHILD_CHUNK_TOKENS and len(child_records) > 1:
                continue

            child_page_start = child_record["page_start"]
            child_page_end = child_record["page_end"]
            child_page_label = (
                str(child_page_start)
                if child_page_start == child_page_end
                else f"{child_page_start}-{child_page_end}"
            )

            child_chunks.append(
                {
                    "chunk_id": f"{parent['parent_id']}-child-{child_index}",
                    "parent_id": parent["parent_id"],
                    "chunk_type": "child",
                    "document_id": parent["document_id"],
                    "file_hash": parent["file_hash"],
                    "file_name": parent["file_name"],
                    "source": parent["source"],
                    "heading": parent["heading"],
                    "section_path": parent["section_path"],
                    "page": child_page_label,
                    "page_start": child_page_start,
                    "page_end": child_page_end,
                    "extraction_method": ",".join(extraction_methods),
                    "extraction_methods": extraction_methods,
                    "page_types": page_types,
                    "table_count": parent["table_count"],
                    "image_count": parent["image_count"],
                    "drawing_count": parent["drawing_count"],
                    "ocr_error_count": parent["ocr_error_count"],
                    "ocr_skipped_count": parent["ocr_skipped_count"],
                    "token_count": token_count,
                    "parent_token_count": parent_token_count,
                    "text": child_text,
                }
            )

    return child_chunks


def chunk_documents(documents):
    parent_sections = build_parent_sections(documents)
    child_chunks = build_child_chunks(parent_sections)

    save_json(parent_sections, PARENT_SECTIONS_PATH)
    save_json(child_chunks, CHILD_CHUNKS_PATH)
    save_chunks_to_file(child_chunks)

    return child_chunks


def make_json_safe(item):
    if isinstance(item, set):
        return sorted(item)

    if isinstance(item, dict):
        return {key: make_json_safe(value) for key, value in item.items()}

    if isinstance(item, list):
        return [make_json_safe(value) for value in item]

    return item


def save_json(data, file_path):
    with open(file_path, "w", encoding="utf8") as file:
        json.dump(make_json_safe(data), file, indent=2, ensure_ascii=False)


def save_chunks_to_file(chunks, file_path=CHUNKS_DEBUG_PATH):
    save_json(chunks, file_path)
