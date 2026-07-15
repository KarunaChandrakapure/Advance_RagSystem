import argparse
import compileall
from pathlib import Path

from diagnose_rag import print_report as print_diagnostics_report
from evaluate_rag import run_evaluation, print_report as print_evaluation_report
from rag.diagnostics import build_diagnostics_report


def parse_args():
    parser = argparse.ArgumentParser(description="Run production sanity checks for the RAG pipeline.")
    parser.add_argument(
        "--with-generation",
        action="store_true",
        help="Include generation checks in evaluation.",
    )
    parser.add_argument(
        "--fail-on-warning",
        action="store_true",
        help="Fail when diagnostics status is warning or not_ready.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not write evaluation/eval_report.json during the check.",
    )
    return parser.parse_args()


def compile_project():
    paths = [
        Path("rag"),
        Path("index_documents.py"),
        Path("query_index.py"),
        Path("evaluate_rag.py"),
        Path("diagnose_rag.py"),
        Path("preflight_corpus.py"),
        Path("seal_index.py"),
        Path("run_api.py"),
        Path("check_rag.py"),
    ]

    success = True
    for path in paths:
        if path.is_dir():
            success = compileall.compile_dir(str(path), quiet=1) and success
        elif path.exists():
            success = compileall.compile_file(str(path), quiet=1) and success

    return success


def evaluation_passed(report):
    summary = report["summary"]
    evaluated_cases = summary.get("evaluated_cases", 0)

    if evaluated_cases == 0:
        return False

    retrieval_passed = summary.get("retrieval_passed", 0) == evaluated_cases
    if not report.get("with_generation"):
        return retrieval_passed

    return (
        retrieval_passed
        and summary.get("answer_passed", 0) == evaluated_cases
        and summary.get("citation_passed", 0) == evaluated_cases
    )


def main():
    args = parse_args()
    failures = []

    print("RAG Production Check")
    print("=" * 40)

    if compile_project():
        print("[PASS] Python syntax")
    else:
        print("[FAIL] Python syntax")
        failures.append("Python syntax check failed")

    print()
    diagnostics_report = build_diagnostics_report()
    print_diagnostics_report(diagnostics_report)
    if diagnostics_report["status"] == "not_ready":
        failures.append("Diagnostics status is not_ready")
    if args.fail_on_warning and diagnostics_report["status"] != "ok":
        failures.append(f"Diagnostics status is {diagnostics_report['status']}")

    print()
    evaluation_report = run_evaluation(
        with_generation=args.with_generation,
        save_report=not args.dry_run,
    )
    print_evaluation_report(evaluation_report, saved=not args.dry_run)
    if evaluation_passed(evaluation_report):
        print("[PASS] Evaluation")
    else:
        print("[FAIL] Evaluation")
        failures.append("Evaluation did not pass")

    if failures:
        print()
        print("Failures")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)

    print()
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
