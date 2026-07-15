import argparse

from rag.preflight import analyze_corpus, preflight_to_json


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze PDFs before indexing without running OCR.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full preflight report as JSON.",
    )
    parser.add_argument(
        "--include-pages",
        action="store_true",
        help="Include page-level records in the JSON report.",
    )
    return parser.parse_args()


def print_report(report):
    print("RAG Corpus Preflight")
    print("=" * 40)
    print(f"Status: {report['status']}")
    print(f"PDFs: {report['pdf_count']}")
    print(f"Pages: {report['total_pages']}")
    print(f"OCR enabled: {'yes' if report['ocr_enabled'] else 'no'}")
    print(f"OCR page budget per document: {report['ocr_page_budget']}")
    print(f"OCR candidate pages: {report['total_ocr_candidate_pages']}")
    print(f"OCR pages skipped by budget: {report['total_ocr_pages_skipped_by_budget']}")
    print()

    for pdf in report["pdfs"]:
        print(pdf["file_name"])
        print(f"  pages: {pdf['total_pages']}")
        print(f"  text pages: {pdf['text_pages']}")
        print(f"  visual pages: {pdf['visual_pages']}")
        print(f"  OCR candidates: {pdf['ocr_candidate_pages']}")
        print(f"  OCR allowed: {pdf['ocr_pages_allowed']}")
        print(f"  OCR skipped by budget: {pdf['ocr_pages_skipped_by_budget']}")
        print(f"  avg text chars/page: {pdf['average_text_chars_per_page']}")
        print(f"  risk: {pdf['risk_level']}")

        if pdf["warnings"]:
            print("  warnings:")
            for warning in pdf["warnings"]:
                print(f"  - {warning}")
        print()


def main():
    args = parse_args()
    report = analyze_corpus(include_pages=args.include_pages)

    if args.json:
        print(preflight_to_json(report))
    else:
        print_report(report)


if __name__ == "__main__":
    main()
