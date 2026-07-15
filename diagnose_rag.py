import argparse

from rag.diagnostics import build_diagnostics_report, diagnostics_to_json


def parse_args():
    parser = argparse.ArgumentParser(description="Audit RAG corpus, index, and evaluation health.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full diagnostics report as JSON.",
    )
    parser.add_argument(
        "--fail-on-warning",
        action="store_true",
        help="Exit with code 1 when diagnostics status is not ok.",
    )
    return parser.parse_args()


def print_bool(name, value):
    label = "yes" if value else "no"
    print(f"{name}: {label}")


def print_source_list(title, sources):
    print(title)
    if not sources:
        print("  none")
        return

    for source in sources:
        print(f"  - {source.get('file_name') or source.get('source')}")


def print_report(report):
    checks = report["checks"]
    corpus = report["corpus"]
    index = report["index"]
    differences = report["differences"]
    evaluation = report["evaluation"]
    preflight = report.get("preflight", {})

    print("RAG Diagnostics")
    print("=" * 40)
    print(f"Status: {report['status']}")
    print()

    print("Index")
    print_bool("  FAISS ready", checks["faiss_ready"])
    print_bool("  BM25 ready", checks["bm25_ready"])
    print_bool("  metadata ready", checks["metadata_ready"])
    print_bool("  artifact manifest ready", checks["artifact_manifest_ready"])
    print_bool("  artifacts verified", checks["artifacts_verified"])
    print_bool("  config current", checks["index_config_current"])
    print_bool("  sources current", checks["source_manifest_current"])
    print(f"  chunks: {index.get('chunk_count')}")
    print(f"  vectors: {index.get('vector_count')}")
    print(f"  pipeline: {index.get('pipeline_version')}")
    print(f"  embedding: {index.get('embedding_model')}")
    print()

    print("Corpus")
    print(f"  configured inputs: {', '.join(report['configured_pdf_inputs'])}")
    print(f"  PDFs on disk: {corpus['pdf_count']}")
    print(f"  indexed PDFs: {index['source_count']}")
    print_source_list("  indexed sources:", index["sources"])
    print()

    print("Differences")
    print_source_list("  PDFs on disk but not indexed:", differences["missing_from_index"])
    print_source_list("  indexed PDFs missing from disk:", differences["indexed_but_missing"])
    print_source_list("  PDFs changed since indexing:", differences["changed_since_index"])
    print()

    if preflight:
        print("Preflight")
        print(f"  PDFs: {preflight.get('pdf_count')}")
        print(f"  pages: {preflight.get('total_pages')}")
        print(f"  OCR candidate pages: {preflight.get('total_ocr_candidate_pages')}")
        print(f"  OCR page budget per document: {preflight.get('ocr_page_budget')}")
        print(f"  OCR pages skipped by budget: {preflight.get('total_ocr_pages_skipped_by_budget')}")
        if preflight.get("high_risk_documents"):
            print("  high-risk documents:")
            for file_name in preflight["high_risk_documents"]:
                print(f"  - {file_name}")
        print()

    print("Evaluation")
    print_bool("  report present", evaluation.get("report_present", False))
    if evaluation.get("summary"):
        summary = evaluation["summary"]
        print(f"  evaluated: {summary.get('evaluated_cases')}/{summary.get('total_cases')}")
        print(f"  retrieval: {summary.get('retrieval_passed')}/{summary.get('evaluated_cases')}")
        if evaluation.get("with_generation"):
            print(f"  answers: {summary.get('answer_passed')}/{summary.get('evaluated_cases')}")
            print(f"  citations: {summary.get('citation_passed')}/{summary.get('evaluated_cases')}")
    if evaluation.get("skipped_cases"):
        print("  skipped cases:")
        for case in evaluation["skipped_cases"]:
            print(f"  - {case.get('id')}: {case.get('reason')}")
    print()

    print("Recommended Actions")
    if report["actions"]:
        for action in report["actions"]:
            print(f"  - {action}")
    else:
        print("  none")


def main():
    args = parse_args()
    report = build_diagnostics_report()

    if args.json:
        print(diagnostics_to_json(report))
    else:
        print_report(report)

    if args.fail_on_warning and report["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
