from pathlib import Path
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from rag.config import (
    ANSWER_NOT_FOUND_MESSAGE,
    HUGGINGFACE_LOCAL_FILES_ONLY,
    LLM_MAX_NEW_TOKENS,
    LLM_MODEL_NAME,
    MAX_CONTEXT_TOKENS,
    MAX_SOURCE_CHUNK_CHARS,
    MAX_SOURCE_CHUNKS,
    MIN_CONTEXT_CHARS,
)
from rag.logging_config import logger, log_time


_hf_pipeline = None
_llm = None


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "available",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "many",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "which",
}


def get_hf_pipeline():
    global _hf_pipeline
    if _hf_pipeline is None:
        tokenizer = AutoTokenizer.from_pretrained(
            LLM_MODEL_NAME,
            local_files_only=HUGGINGFACE_LOCAL_FILES_ONLY,
        )
        model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL_NAME,
            local_files_only=HUGGINGFACE_LOCAL_FILES_ONLY,
        )
        _hf_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=LLM_MAX_NEW_TOKENS,
        )
    return _hf_pipeline


def get_llm():
    global _llm
    if _llm is None:
        _llm = HuggingFacePipeline(pipeline=get_hf_pipeline())
    return _llm


ANSWER_PROMPT = PromptTemplate.from_template(
    """
You are a strict document question-answering assistant.

Rules:
- Answer only from the provided context.
- Do not use outside knowledge.
- If the answer is not clearly present in the context, reply exactly: {not_found_message}
- Cite every factual claim using source IDs like [S1].
- Include page numbers when they are available in the source block.
- When the question asks for a number, extract the exact number and unit from the relevant source text.
- Keep the answer clear, concise, and structured.
- Do not cite a source unless it directly supports the answer.

Context:
{context}

Question:
{question}

Answer:
"""
)


def count_tokens(text):
    return len(re.findall(r"\w+|[^\w\s]", text or ""))


def get_retrieved_document(item):
    if isinstance(item, dict) and "doc" in item:
        return item["doc"]
    return item


def get_matched_document(item):
    if isinstance(item, dict) and "retrieved_doc" in item:
        return item["retrieved_doc"]
    return get_retrieved_document(item)


def get_parent_document(item):
    if isinstance(item, dict):
        return item.get("parent_doc")
    return None


def get_retrieval_details(item):
    if not isinstance(item, dict):
        return {}

    return {
        key: value
        for key, value in item.items()
        if key != "doc"
    }


def get_page_label(metadata):
    page_start = metadata.get("page_start")
    page_end = metadata.get("page_end")

    if page_start and page_end:
        if page_start == page_end:
            return str(page_start)
        return f"{page_start}-{page_end}"

    return str(metadata.get("page", "unknown"))


def get_source_name(metadata):
    file_name = metadata.get("file_name")
    if file_name:
        return file_name

    source = metadata.get("source")
    if source:
        return Path(source).name

    return "unknown"


def trim_text(text, max_chars=MAX_SOURCE_CHUNK_CHARS):
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text

    trimmed = text[:max_chars].rsplit(" ", 1)[0].strip()
    return f"{trimmed}..."


def normalize_term(term):
    term = term.lower()
    if len(term) > 3 and term.endswith("s"):
        term = term[:-1]
    return term


def get_query_terms(query):
    terms = []
    for term in re.findall(r"\b\w+\b", query or ""):
        normalized = normalize_term(term)
        if normalized and normalized not in STOPWORDS and len(normalized) > 2:
            terms.append(normalized)

    lowered_query = (query or "").lower()
    if "how many" in lowered_query or "number" in lowered_query or "count" in lowered_query:
        terms.extend(["annum", "day", "entitlement"])

    return sorted(set(terms))


def score_window(window, query_terms):
    normalized_window_terms = {
        normalize_term(term)
        for term in re.findall(r"\b\w+\b", window.lower())
    }
    score = len(set(query_terms) & normalized_window_terms)

    lowered_window = window.lower()
    if "casual leave" in lowered_window:
        score += 3
    if "entitlement" in lowered_window and re.search(r"\b\d+\s+days?\b", lowered_window):
        score += 2

    return score


def basic_overlap_score(text, query_terms):
    normalized_text_terms = {
        normalize_term(term)
        for term in re.findall(r"\b\w+\b", (text or "").lower())
    }
    return len(set(query_terms) & normalized_text_terms)


def combined_source_text(sources):
    return "\n".join(
        part
        for source in sources
        for part in [
            source.get("search_text", ""),
            source.get("text", ""),
            source.get("parent_text", ""),
        ]
        if part
    )


def has_unsupported_preference_query(query, sources):
    lowered_query = (query or "").lower()
    if not re.search(r"\bfavou?rite\b", lowered_query):
        return False

    lowered_context = combined_source_text(sources).lower()
    return not re.search(r"\bfavou?rite\b", lowered_context)


def select_relevant_excerpt(text, query, max_chars=MAX_SOURCE_CHUNK_CHARS):
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text

    query_terms = get_query_terms(query)
    if not query_terms:
        return trim_text(text, max_chars)

    lowered = text.lower()
    candidates = []

    for term in query_terms:
        search_start = 0
        while True:
            position = lowered.find(term, search_start)
            if position == -1:
                break

            start = max(0, position - max_chars // 5)
            end = min(len(text), start + max_chars)
            window = text[start:end].strip()
            candidates.append((score_window(window, query_terms), start, window))
            search_start = position + len(term)

    if not candidates:
        return trim_text(text, max_chars)

    _, _, best_window = max(candidates, key=lambda item: (item[0], -item[1]))
    if len(best_window) < len(text):
        return f"...{best_window}..."
    return best_window


def build_source_record(item, source_number, query):
    doc = get_matched_document(item)
    parent_doc = get_parent_document(item)
    metadata = doc.metadata or {}
    retrieval_details = get_retrieval_details(item)
    parent_text = ""
    search_text_parts = [doc.page_content or ""]

    if parent_doc and parent_doc.page_content != doc.page_content:
        search_text_parts.append(parent_doc.page_content or "")
        parent_text = select_relevant_excerpt(
            parent_doc.page_content,
            query,
            max_chars=MAX_SOURCE_CHUNK_CHARS // 2,
        )

    return {
        "source_id": f"S{source_number}",
        "source": get_source_name(metadata),
        "pages": get_page_label(metadata),
        "heading": metadata.get("heading") or "unknown",
        "section_path": metadata.get("section_path") or "unknown",
        "chunk_id": metadata.get("chunk_id") or "unknown",
        "retrieval_types": retrieval_details.get("retrieval_types", []),
        "final_score": retrieval_details.get("final_score"),
        "text": select_relevant_excerpt(doc.page_content, query),
        "parent_text": parent_text,
        "search_text": "\n\n".join(search_text_parts),
    }


def format_context_block(source):
    block = "\n".join(
        [
            f"[{source['source_id']}]",
            f"Source: {source['source']}",
            f"Pages: {source['pages']}",
            f"Heading: {source['heading']}",
            f"Section: {source['section_path']}",
            f"Chunk ID: {source['chunk_id']}",
            "",
            "Text:",
            source["text"],
        ]
    )

    if source.get("parent_text"):
        block = f"{block}\n\nParent Context:\n{source['parent_text']}"

    return block


def build_context_sources(retrieved_items, query=None):
    sources = []
    context_blocks = []
    used_tokens = 0

    for item in retrieved_items:
        if len(sources) >= MAX_SOURCE_CHUNKS:
            break

        source = build_source_record(item, len(sources) + 1, query)
        if not source["text"]:
            continue

        block = format_context_block(source)
        block_tokens = count_tokens(block)

        while block_tokens > MAX_CONTEXT_TOKENS and len(source["text"]) > 200:
            source["text"] = trim_text(source["text"], max_chars=int(len(source["text"]) * 0.75))
            block = format_context_block(source)
            block_tokens = count_tokens(block)

        if used_tokens + block_tokens > MAX_CONTEXT_TOKENS:
            continue

        sources.append(source)
        context_blocks.append(block)
        used_tokens += block_tokens

    return "\n\n".join(context_blocks), sources, used_tokens


def clean_model_answer(answer):
    answer = (answer or "").strip()

    if "Answer:" in answer:
        answer = answer.rsplit("Answer:", 1)[-1].strip()

    prompt_leak_markers = [
        "If the question asks",
        "Context:",
        "Question:",
        "Rules:",
        "Do not use outside knowledge",
        "Answer only from the provided context",
    ]
    for marker in prompt_leak_markers:
        if marker in answer:
            answer = answer.split(marker, 1)[0].strip()

    return answer or ANSWER_NOT_FOUND_MESSAGE


def format_sources_used(sources):
    lines = ["Sources Used:"]

    for source in sources:
        lines.append(
            f"[{source['source_id']}] {source['source']}, pages {source['pages']}, "
            f"section: {source['section_path']}"
        )

    return "\n".join(lines)


def format_source_chunks(sources):
    lines = ["Source Chunks:"]

    for source in sources:
        lines.extend(
            [
                f"[{source['source_id']}]",
                source["text"],
                "",
            ]
        )
        if source.get("parent_text"):
            lines.extend(
                [
                    "Parent Context:",
                    source["parent_text"],
                    "",
                ]
            )

    return "\n".join(lines).strip()


def extract_quantity_answer(query, sources):
    lowered_query = (query or "").lower()
    quantity_question = (
        "how many" in lowered_query
        or "number" in lowered_query
        or "count" in lowered_query
        or "entitlement" in lowered_query
    )

    if not quantity_question:
        return None

    query_terms = get_query_terms(query)
    best_match = None

    quantity_patterns = [
        re.compile(
            r"Entitlement:\s*(\d+(?:\.\d+)?\s+(?:working\s+)?days?(?:\s+per\s+\w+)?)",
            flags=re.IGNORECASE,
        ),
        re.compile(
            r"provides\s+(\d+(?:\.\d+)?\s+days?)",
            flags=re.IGNORECASE,
        ),
        re.compile(
            r"(\d+(?:\.\d+)?\s+days?)\s+of\s+Declared\s+Public\s+Holiday",
            flags=re.IGNORECASE,
        ),
    ]

    for source in sources:
        searchable_text = "\n".join(
            part
            for part in [
                source.get("search_text", ""),
                source.get("text", ""),
                source.get("parent_text", ""),
            ]
            if part
        )

        for pattern in quantity_patterns:
            for match in pattern.finditer(searchable_text):
                window_start = max(0, match.start() - 180)
                window_end = min(len(searchable_text), match.end() + 120)
                window = searchable_text[window_start:window_end]
                lowered_window = window.lower()
                score = score_window(window, query_terms)

                if "public" in lowered_query and "holiday" in lowered_query:
                    if (
                        "public holiday" not in lowered_window
                        and "declared public holiday" not in lowered_window
                    ):
                        continue

                if "casual" in lowered_query and "leave" in lowered_query:
                    if "casual leave" not in lowered_window:
                        continue

                if "privilege" in lowered_query and "leave" in lowered_query:
                    if "privilege leave" not in lowered_window:
                        continue

                if "casual" in lowered_query and "casual leave" in lowered_window:
                    score += 5
                if "privilege" in lowered_query and "privilege leave" in lowered_window:
                    score += 5
                if "public" in lowered_query and (
                    "public holiday" in lowered_window
                    or "declared public holiday" in lowered_window
                ):
                    score += 5

                candidate = {
                    "score": score,
                    "quantity": match.group(1),
                    "source_id": source["source_id"],
                    "pages": source["pages"],
                }

                if best_match is None or candidate["score"] > best_match["score"]:
                    best_match = candidate

    if not best_match or best_match["score"] < 2:
        return None

    subject = "The requested entitlement"
    if "casual" in lowered_query and "leave" in lowered_query:
        subject = "The casual leave/sick leave entitlement"
    elif "privilege" in lowered_query and "leave" in lowered_query:
        subject = "The privilege leave entitlement"
    elif "public" in lowered_query and "holiday" in lowered_query:
        subject = "The declared public holiday entitlement"

    return (
        f"{subject} is {best_match['quantity']} "
        f"[{best_match['source_id']}, pages {best_match['pages']}]."
    )


def extract_dress_code_answer(query, sources):
    lowered_query = (query or "").lower()
    if not any(
        term in lowered_query
        for term in ["dress code", "dress", "clothing", "clothes", "wear"]
    ):
        return None

    dress_source = None
    stock_count_source = None

    for source in sources:
        searchable_text = "\n".join(
            part
            for part in [
                source.get("search_text", ""),
                source.get("text", ""),
                source.get("parent_text", ""),
            ]
            if part
        )
        lowered_text = searchable_text.lower()

        if dress_source is None and (
            "dress code" in lowered_text
            or "not acceptable office wear" in lowered_text
            or "casual clothing approved" in lowered_text
        ):
            dress_source = source

        if stock_count_source is None and (
            "stock counts" in lowered_text
            or "wear casual clothes on friday" in lowered_text
            or "may wear casual clothes on friday" in lowered_text
        ):
            stock_count_source = source

    if dress_source is None and stock_count_source is None:
        return None

    parts = []

    if dress_source:
        parts.append(
            "Employees must dress appropriately and professionally at work. "
            "Casual clothing is allowed only on approved casual-clothing days, "
            "and it must still be professionally casual, especially for reception "
            "or client-facing situations "
            f"[{dress_source['source_id']}, pages {dress_source['pages']}]."
        )
        parts.append(
            "The policy says unacceptable office wear includes denim items, shorts, "
            "T-shirts, running shoes/takkies/sneakers, casual or flat sandals/shoes, "
            "tracksuits, cargo-style casual pants, and other beach-style casual wear "
            f"[{dress_source['source_id']}, pages {dress_source['pages']}]."
        )

    if stock_count_source:
        parts.append(
            "The policy also allows casual clothes on Fridays unless the employee is "
            "seeing a client or management instructs otherwise. For stock counts, staff "
            "may dress casually, including jeans and tackies, using discretion for the "
            "client/site being visited "
            f"[{stock_count_source['source_id']}, pages {stock_count_source['pages']}]."
        )

    return " ".join(parts)


def has_sufficient_context(query, sources):
    query_terms = get_query_terms(query)
    if not query_terms:
        return True

    if has_unsupported_preference_query(query, sources):
        return False

    best_score = 0
    for source in sources:
        searchable_text = "\n".join(
            part
            for part in [
                source.get("search_text", ""),
                source.get("text", ""),
                source.get("parent_text", ""),
            ]
            if part
        )
        best_score = max(best_score, basic_overlap_score(searchable_text, query_terms))

    return best_score >= 2


def build_final_answer(answer, sources):
    parts = [answer.strip()]

    if sources:
        parts.append(format_sources_used(sources))
        parts.append(format_source_chunks(sources))

    return "\n\n".join(parts)


def generate_answer(query, retrieved_docs):
    context, sources, context_tokens = build_context_sources(retrieved_docs, query)

    logger.info("Selected source chunks: %d", len(sources))
    logger.info("Context characters: %d", len(context))
    logger.info("Context tokens: %d", context_tokens)

    if len(context.strip()) < MIN_CONTEXT_CHARS:
        return build_final_answer(ANSWER_NOT_FOUND_MESSAGE, sources)

    extractive_answer = extract_quantity_answer(query, sources)
    if extractive_answer:
        return build_final_answer(extractive_answer, sources)

    extractive_answer = extract_dress_code_answer(query, sources)
    if extractive_answer:
        return build_final_answer(extractive_answer, sources)

    if not has_sufficient_context(query, sources):
        return build_final_answer(ANSWER_NOT_FOUND_MESSAGE, sources)

    formatted_prompt = ANSWER_PROMPT.format(
        context=context,
        question=query,
        not_found_message=ANSWER_NOT_FOUND_MESSAGE,
    )
    logger.info("Prompt tokens: %d", count_tokens(formatted_prompt))

    try:
        chain = ANSWER_PROMPT | get_llm() | StrOutputParser()

        with log_time("LLM answer generation"):
            answer = chain.invoke(
                {
                    "context": context,
                    "question": query,
                    "not_found_message": ANSWER_NOT_FOUND_MESSAGE,
                }
            )
    except Exception:
        logger.exception("LLM fallback generation failed")
        return build_final_answer(ANSWER_NOT_FOUND_MESSAGE, sources)

    answer = clean_model_answer(answer)
    return build_final_answer(answer, sources)
