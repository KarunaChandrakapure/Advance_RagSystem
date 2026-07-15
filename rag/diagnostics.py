import hashlib
import json
from pathlib import Path

from rag.config import (
    BM25_INDEX_PATH,
    EMBEDDING_MODEL_NAME,
    EVALUATION_REPORT_PATH,
    FAISS_INDEX_PATH,
    INDEX_ARTIFACT_MANIFEST_PATH,
    INDEX_METADATA_PATH,
    INDEX_VERSION,
    PDF_INPUT_PATHS,
    PIPELINE_VERSION,
    VERIFY_INDEX_ARTIFACTS,
)
from rag.artifact_integrity import verify_artifact_manifest
from rag.index_metadata import load_json
from rag.preflight import analyze_corpus


def resolve_configured_pdfs(input_paths=PDF_INPUT_PATHS):
    pdf_paths = []

    for input_path in input_paths:
        path = Path(input_path)
        if path.is_file() and path.suffix.lower() == ".pdf":
            pdf_paths.append(path)
        elif path.is_dir():
            pdf_paths.extend(sorted(path.glob("*.pdf")))

    return sorted(set(pdf_paths), key=lambda item: str(item))


def file_hash(path):
    sha256 = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)
    return sha256.hexdigest()


def normalize_path(path):
    return str(Path(path).resolve()).lower()


def source_record(path):
    path = Path(path)
    return {
        "source": str(path),
        "normalized_source": normalize_path(path),
        "file_name": path.name,
        "file_hash": file_hash(path),
        "file_size": path.stat().st_size,
        "modified_time": path.stat().st_mtime,
    }


def indexed_source_record(source):
    source_path = source.get("source") or source.get("file_name") or ""
    record = dict(source)
    record["normalized_source"] = normalize_path(source_path)
    return record


def faiss_files_ready(path=FAISS_INDEX_PATH):
    path = Path(path)
    return (path / "index.faiss").exists() and (path / "index.pkl").exists()


def index_config_current(metadata):
    if not metadata:
        return False

    return (
        metadata.get("index_version") == INDEX_VERSION
        and metadata.get("pipeline_version") == PIPELINE_VERSION
        and metadata.get("embedding_model") == EMBEDDING_MODEL_NAME
    )


def compare_sources(disk_sources, indexed_sources):
    disk_by_source = {
        source["normalized_source"]: source
        for source in disk_sources
    }
    indexed_by_source = {
        source["normalized_source"]: source
        for source in indexed_sources
    }

    missing_from_index = [
        source
        for key, source in disk_by_source.items()
        if key not in indexed_by_source
    ]
    indexed_but_missing = [
        source
        for key, source in indexed_by_source.items()
        if key not in disk_by_source
    ]

    changed_since_index = []
    for key, disk_source in disk_by_source.items():
        indexed_source = indexed_by_source.get(key)
        if not indexed_source:
            continue

        if disk_source.get("file_hash") != indexed_source.get("file_hash"):
            changed_since_index.append(
                {
                    "source": disk_source["source"],
                    "file_name": disk_source["file_name"],
                    "current_hash": disk_source["file_hash"],
                    "indexed_hash": indexed_source.get("file_hash"),
                }
            )

    return {
        "missing_from_index": missing_from_index,
        "indexed_but_missing": indexed_but_missing,
        "changed_since_index": changed_since_index,
        "source_manifest_current": not (
            missing_from_index
            or indexed_but_missing
            or changed_since_index
        ),
    }


def summarize_evaluation_report(path=EVALUATION_REPORT_PATH):
    report = load_json(path)
    if not report:
        return {
            "report_present": False,
            "path": path,
        }

    skipped_cases = [
        {
            "id": case.get("id"),
            "reason": case.get("skip_reason"),
        }
        for case in report.get("cases", [])
        if case.get("skipped")
    ]

    return {
        "report_present": True,
        "path": path,
        "with_generation": report.get("with_generation"),
        "indexed_sources": report.get("indexed_sources", []),
        "summary": report.get("summary", {}),
        "skipped_cases": skipped_cases,
    }


def build_diagnostics_report():
    metadata = load_json(INDEX_METADATA_PATH) or {}
    disk_sources = [source_record(path) for path in resolve_configured_pdfs()]
    indexed_sources = [
        indexed_source_record(source)
        for source in metadata.get("sources", [])
    ]
    source_comparison = compare_sources(disk_sources, indexed_sources)
    artifact_verification = verify_artifact_manifest()
    preflight = analyze_corpus(include_pages=False)

    checks = {
        "faiss_ready": faiss_files_ready(FAISS_INDEX_PATH),
        "bm25_ready": Path(BM25_INDEX_PATH).exists(),
        "metadata_ready": bool(metadata),
        "index_config_current": index_config_current(metadata),
        "source_manifest_current": source_comparison["source_manifest_current"],
        "artifact_manifest_ready": artifact_verification["manifest_present"],
        "artifacts_verified": artifact_verification["verified"],
        "artifact_verification_required": VERIFY_INDEX_ARTIFACTS,
    }

    evaluation = summarize_evaluation_report()
    actions = recommended_actions(
        checks,
        source_comparison,
        evaluation,
        disk_sources,
        preflight,
    )
    status = "ok" if not actions else "warning"
    if (
        not checks["faiss_ready"]
        or not checks["bm25_ready"]
        or not checks["metadata_ready"]
        or (VERIFY_INDEX_ARTIFACTS and not checks["artifacts_verified"])
    ):
        status = "not_ready"

    return {
        "status": status,
        "checks": checks,
        "configured_pdf_inputs": [str(path) for path in PDF_INPUT_PATHS],
        "corpus": {
            "pdf_count": len(disk_sources),
            "pdfs": disk_sources,
        },
        "index": {
            "index_path": FAISS_INDEX_PATH,
            "bm25_index_path": BM25_INDEX_PATH,
            "metadata_path": INDEX_METADATA_PATH,
            "artifact_manifest_path": INDEX_ARTIFACT_MANIFEST_PATH,
            "index_version": metadata.get("index_version"),
            "pipeline_version": metadata.get("pipeline_version"),
            "embedding_model": metadata.get("embedding_model"),
            "created_at": metadata.get("created_at"),
            "chunk_count": metadata.get("chunk_count"),
            "vector_count": metadata.get("vector_count"),
            "source_count": len(indexed_sources),
            "sources": indexed_sources,
        },
        "artifact_integrity": artifact_verification,
        "preflight": preflight,
        "differences": source_comparison,
        "evaluation": evaluation,
        "actions": actions,
    }


def recommended_actions(checks, source_comparison, evaluation, disk_sources, preflight=None):
    actions = []

    if not disk_sources:
        actions.append("Add one or more PDF files to the configured input path.")

    if not checks["faiss_ready"] or not checks["bm25_ready"] or not checks["metadata_ready"]:
        actions.append("Run `python .\\index_documents.py` to build the RAG index.")

    if checks.get("artifact_verification_required") and not checks.get("artifacts_verified"):
        if not checks.get("artifact_manifest_ready"):
            actions.append("Run `python .\\seal_index.py` to create the index artifact manifest.")
        else:
            actions.append("Rebuild the index because artifact integrity verification failed.")

    if not checks["index_config_current"]:
        actions.append("Run `python .\\index_documents.py` because index config is stale.")

    if not source_comparison["source_manifest_current"]:
        actions.append("Run `python .\\index_documents.py` because indexed sources differ from disk.")

    if evaluation.get("skipped_cases"):
        actions.append("Review skipped evaluation cases; they may reference PDFs that are not indexed.")

    if preflight and preflight.get("total_ocr_pages_skipped_by_budget"):
        actions.append("Review OCR budget settings before rebuilding; some OCR pages will be skipped.")

    if preflight and preflight.get("high_risk_documents"):
        actions.append("Review OCR-heavy PDFs before rebuilding the full corpus.")

    return sorted(set(actions))


def diagnostics_to_json(report):
    return json.dumps(report, indent=2, ensure_ascii=False)
