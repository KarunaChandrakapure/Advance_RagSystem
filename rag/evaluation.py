import json
import re
from pathlib import Path

from rag.config import EVALUATION_DATASET_PATH, EVALUATION_REPORT_PATH


def load_eval_dataset(path=EVALUATION_DATASET_PATH):
    with open(path, "r", encoding="utf8") as file:
        return json.load(file)


def save_eval_report(report, path=EVALUATION_REPORT_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)


def get_result_documents(results):
    docs = []

    for item in results:
        if isinstance(item, dict):
            for key in ["retrieved_doc", "parent_doc", "doc"]:
                doc = item.get(key)
                if doc is not None:
                    docs.append(doc)
        else:
            docs.append(item)

    return docs


def collect_context_text(results):
    return "\n\n".join(
        doc.page_content or ""
        for doc in get_result_documents(results)
    )


def collect_source_names(results):
    source_names = set()

    for doc in get_result_documents(results):
        metadata = doc.metadata or {}
        source_name = metadata.get("file_name") or metadata.get("source")
        if source_name:
            source_names.add(Path(source_name).name)

    return source_names


def contains_all(text, expected_values):
    lowered_text = (text or "").lower()
    missing = [
        value
        for value in expected_values
        if value.lower() not in lowered_text
    ]
    return len(missing) == 0, missing


def validate_retrieval_case(case, results):
    context_text = collect_context_text(results)
    source_names = collect_source_names(results)

    expected_source = case.get("expected_source")
    source_hit = True if expected_source is None else expected_source in source_names

    context_hit, missing_context = contains_all(
        context_text,
        case.get("expected_context_contains", []),
    )

    return {
        "source_hit": source_hit,
        "context_hit": context_hit,
        "missing_context": missing_context,
        "sources_found": sorted(source_names),
        "retrieved_count": len(results),
    }


def validate_answer_case(case, answer):
    answer_hit, missing_answer = contains_all(
        answer,
        case.get("expected_answer_contains", []),
    )

    if case.get("expect_not_found"):
        answer_hit = "not found in document" in (answer or "").lower()
        missing_answer = [] if answer_hit else ["Not found in document"]

    return {
        "answer_hit": answer_hit,
        "missing_answer": missing_answer,
        "citation_ids": extract_citation_ids(answer),
    }


def extract_citation_ids(answer):
    return sorted(set(re.findall(r"\[S\d+\]", answer or "")))


def extract_source_ids(answer):
    source_ids = set()
    in_sources_used = False

    for line in (answer or "").splitlines():
        stripped = line.strip()

        if stripped == "Sources Used:":
            in_sources_used = True
            continue

        if stripped == "Source Chunks:":
            break

        if in_sources_used:
            match = re.match(r"(\[S\d+\])", stripped)
            if match:
                source_ids.add(match.group(1))

    return sorted(source_ids)


def validate_citations(answer):
    citation_ids = extract_citation_ids(answer)
    source_ids = extract_source_ids(answer)
    unknown_citations = sorted(set(citation_ids) - set(source_ids))

    return {
        "citation_hit": len(unknown_citations) == 0,
        "citation_ids": citation_ids,
        "source_ids": source_ids,
        "unknown_citations": unknown_citations,
    }


def summarize_results(case_results):
    total = len(case_results)
    skipped = sum(1 for item in case_results if item.get("skipped"))
    evaluated = total - skipped
    retrieval_passed = sum(
        1
        for item in case_results
        if not item.get("skipped") and item["retrieval_passed"]
    )
    answer_passed = sum(
        1
        for item in case_results
        if not item.get("skipped") and item.get("answer_passed") is not False
    )
    citation_passed = sum(
        1
        for item in case_results
        if not item.get("skipped") and item.get("citation_passed") is not False
    )

    return {
        "total_cases": total,
        "evaluated_cases": evaluated,
        "skipped_cases": skipped,
        "retrieval_passed": retrieval_passed,
        "answer_passed": answer_passed,
        "citation_passed": citation_passed,
        "retrieval_pass_rate": retrieval_passed / evaluated if evaluated else 0,
        "answer_pass_rate": answer_passed / evaluated if evaluated else 0,
        "citation_pass_rate": citation_passed / evaluated if evaluated else 0,
    }
