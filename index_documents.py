import argparse
from pathlib import Path

from rag.artifact_integrity import verify_artifact_manifest
from rag.chunking import chunk_documents
from rag.config import (
    BM25_INDEX_PATH,
    FAISS_INDEX_PATH,
    INDEX_METADATA_PATH,
    PDF_INPUT_PATHS,
    VERIFY_INDEX_ARTIFACTS,
)
from rag.index_metadata import (
    build_index_metadata,
    build_source_manifest,
    index_is_current,
    load_json,
)
from rag.backup_ingestion import calculate_file_hash, read_documents_from_paths, resolve_pdf_paths
from rag.keyword_retrieval import save_bm25_index
from rag.logging_config import logger, log_time
from rag.preflight import analyze_corpus
from rag.vector_store import (
    faiss_index_exists,
    load_vector_store,
    save_vector_store_with_metadata,
    store_data_to_vectordb,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Build or load the local RAG indexes.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show whether indexing would rebuild, but do not write FAISS/BM25/chunk files.",
    )
    return parser.parse_args()


def index_state(source_manifest):
    old_metadata = load_json(INDEX_METADATA_PATH)
    bm25_index_exists = Path(BM25_INDEX_PATH).exists()
    artifact_verification = verify_artifact_manifest()
    artifacts_reusable = (
        artifact_verification["verified"]
        if VERIFY_INDEX_ARTIFACTS
        else True
    )

    current = (
        faiss_index_exists(FAISS_INDEX_PATH)
        and bm25_index_exists
        and index_is_current(old_metadata, source_manifest)
        and artifacts_reusable
    )

    return {
        "current": current,
        "old_metadata": old_metadata,
        "bm25_index_exists": bm25_index_exists,
        "artifact_verification": artifact_verification,
        "artifacts_reusable": artifacts_reusable,
    }


def print_dry_run(source_manifest, state):
    preflight = analyze_corpus()

    print("Index Dry Run")
    print("=" * 40)
    print(f"Configured PDFs: {len(source_manifest)}")
    print(f"Index current: {'yes' if state['current'] else 'no'}")
    print(f"BM25 exists: {'yes' if state['bm25_index_exists'] else 'no'}")
    print(f"Artifacts verified: {'yes' if state['artifacts_reusable'] else 'no'}")
    print(f"Preflight pages: {preflight['total_pages']}")
    print(f"OCR candidate pages: {preflight['total_ocr_candidate_pages']}")
    print(f"OCR skipped by budget: {preflight['total_ocr_pages_skipped_by_budget']}")

    if state["current"]:
        print("Action: would load existing FAISS index.")
    else:
        print("Action: would rebuild chunks, BM25 index, FAISS index, metadata, and artifact manifest.")


def rebuild_index():
    logger.info("FAISS index missing, stale, or unverified. Rebuilding index")

    with log_time("PDF text generation"):
        documents = read_documents_from_paths(PDF_INPUT_PATHS)

    with log_time("Document chunking"):
        chunks = chunk_documents(documents)

    with log_time("BM25 Keyword index save"):
        save_bm25_index(chunks)

    with log_time("FAISS vector store creation"):
        vector_store = store_data_to_vectordb(chunks)

    metadata = build_index_metadata(
        sources=build_source_manifest(resolve_pdf_paths(PDF_INPUT_PATHS), calculate_file_hash),
        chunk_count=len(chunks),
        vector_count=vector_store.index.ntotal,
    )

    with log_time("FAISS index save"):
        save_vector_store_with_metadata(
            vector_store,
            FAISS_INDEX_PATH,
            metadata,
        )

    logger.info("Rebuilt index with %d chunk(s)", len(chunks))
    return vector_store


def main():
    args = parse_args()
    pdf_paths = resolve_pdf_paths(PDF_INPUT_PATHS)
    source_manifest = build_source_manifest(pdf_paths, calculate_file_hash)
    state = index_state(source_manifest)

    logger.info("Resolved %d PDF source(s)", len(pdf_paths))

    if args.dry_run:
        print_dry_run(source_manifest, state)
        return None

    if state["current"]:
        logger.info("Existing FAISS index is current. Loading without rebuild")
        with log_time("FAISS index load"):
            return load_vector_store(FAISS_INDEX_PATH)

    return rebuild_index()


if __name__ == "__main__":
    main()
