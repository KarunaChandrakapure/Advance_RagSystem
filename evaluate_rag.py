import argparse
from pathlib import Path

from rag.config import FAISS_INDEX_PATH, INDEX_METADATA_PATH
from rag.evaluation import (
    load_eval_dataset,
    save_eval_report,
    summarize_results,
    validate_answer_case,
    validate_citations,
    validate_retrieval_case,
)
from rag.index_metadata import load_json
from rag.retrieval import advanced_search
from rag.vector_store import load_vector_store


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval and optional generation.")
    parser.add_argument(
        "--with-generation",
        action="store_true",
        help="Also run the answer generator. This loads the LLM and is slower.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override final retrieval top-k for evaluation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run evaluation without writing evaluation/eval_report.json.",
    )
    return parser.parse_args()


def run_evaluation(with_generation=False, top_k=None, save_report=True):
    dataset = load_eval_dataset()
    index_metadata = load_json(INDEX_METADATA_PATH) or {}
    indexed_sources = {
        Path(source.get("file_name") or source.get("source", "")).name
        for source in index_metadata.get("sources", [])
    }
    vector_store = load_vector_store(FAISS_INDEX_PATH)

    generate_answer = None
    if with_generation:
        from rag.generation import generate_answer

    case_results = []

    for case in dataset:
        expected_source = case.get("expected_source")
        if expected_source and expected_source not in indexed_sources:
            case_results.append(
                {
                    "id": case["id"],
                    "question": case["question"],
                    "skipped": True,
                    "skip_reason": f"Expected source is not indexed: {expected_source}",
                    "retrieval_passed": False,
                }
            )
            continue

        results = advanced_search(
            vector_store,
            case["question"],
            top_k=top_k if top_k is not None else 4,
        )

        retrieval_result = validate_retrieval_case(case, results)
        retrieval_passed = (
            retrieval_result["source_hit"]
            and retrieval_result["context_hit"]
        )

        case_result = {
            "id": case["id"],
            "question": case["question"],
            "retrieval": retrieval_result,
            "retrieval_passed": retrieval_passed,
        }

        if with_generation:
            answer = generate_answer(case["question"], results)
            answer_result = validate_answer_case(case, answer)
            citation_result = validate_citations(answer)

            case_result.update(
                {
                    "answer": answer,
                    "answer_check": answer_result,
                    "citation_check": citation_result,
                    "answer_passed": answer_result["answer_hit"],
                    "citation_passed": citation_result["citation_hit"],
                }
            )

        case_results.append(case_result)

    report = {
        "with_generation": with_generation,
        "indexed_sources": sorted(indexed_sources),
        "summary": summarize_results(case_results),
        "cases": case_results,
    }
    if save_report:
        save_eval_report(report)
    return report


def print_report(report, saved=True):
    summary = report["summary"]

    print("RAG Evaluation")
    print("=" * 40)
    print(f"Cases: {summary['total_cases']}")
    print(f"Evaluated: {summary['evaluated_cases']}")
    print(f"Skipped: {summary['skipped_cases']}")
    print(f"Retrieval: {summary['retrieval_passed']}/{summary['evaluated_cases']}")

    if report["with_generation"]:
        print(f"Answers: {summary['answer_passed']}/{summary['evaluated_cases']}")
        print(f"Citations: {summary['citation_passed']}/{summary['evaluated_cases']}")

    print()

    for case in report["cases"]:
        if case.get("skipped"):
            print(f"[SKIP] {case['id']}")
            print(f"  reason: {case['skip_reason']}")
            continue

        status = "PASS" if case["retrieval_passed"] else "FAIL"
        print(f"[{status}] {case['id']}")

        if not case["retrieval_passed"]:
            retrieval = case["retrieval"]
            print(f"  sources_found: {retrieval['sources_found']}")
            print(f"  missing_context: {retrieval['missing_context']}")

        if "answer_passed" in case and not case["answer_passed"]:
            print(f"  missing_answer: {case['answer_check']['missing_answer']}")

        if "citation_passed" in case and not case["citation_passed"]:
            print(f"  unknown_citations: {case['citation_check']['unknown_citations']}")

    print()
    if saved:
        print("Report saved to evaluation/eval_report.json")
    else:
        print("Dry run: report was not written")


def main():
    args = parse_args()
    report = run_evaluation(
        with_generation=args.with_generation,
        top_k=args.top_k,
        save_report=not args.dry_run,
    )
    print_report(report, saved=not args.dry_run)


if __name__ == "__main__":
    main()
