from pathlib import Path

from rag.config import PDF_INPUT_PATHS,FAISS_INDEX_PATH,INDEX_METADATA_PATH,BM25_INDEX_PATH,VERIFY_INDEX_ARTIFACTS
from rag.artifact_integrity import verify_artifact_manifest
from rag.ingestion import read_documents_from_paths , resolve_pdf_paths , calculate_file_hash
from rag.chunking import chunk_documents 
from rag.keyword_retrieval import save_bm25_index
from rag.vector_store import store_data_to_vectordb , save_vector_store_with_metadata , load_vector_store, faiss_index_exists
from rag.index_metadata import build_index_metadata , build_source_manifest , index_is_current , load_json
from rag.logging_config import logger,log_time

pdf_paths = resolve_pdf_paths(PDF_INPUT_PATHS)

source_manifest = build_source_manifest(
    pdf_paths,calculate_file_hash,
)

old_metadata = load_json(INDEX_METADATA_PATH)

bm25_index_exists = Path(BM25_INDEX_PATH).exists()
artifact_verification = verify_artifact_manifest()
artifacts_reusable = (
    artifact_verification["verified"]
    if VERIFY_INDEX_ARTIFACTS
    else True
)

if (
    faiss_index_exists(FAISS_INDEX_PATH)
    and bm25_index_exists
    and index_is_current(old_metadata,source_manifest)
    and artifacts_reusable
):
    logger.info("Existing FAISS index is current. Loading without rebuild")

    with log_time('FAISS index load'):
        vector_store = load_vector_store(FAISS_INDEX_PATH)
else:
    logger.info('FAISS index missing, stale, or unverified. Rebuilding index')
    with log_time("PDF text generation"):
        documents = read_documents_from_paths(PDF_INPUT_PATHS)

    with log_time("Document chunking"):
        chunks = chunk_documents(documents)

    with log_time("BM25 Keyword index save"):
        save_bm25_index(chunks)  

    with log_time("FAISS vector store creation"):
        vector_store = store_data_to_vectordb(chunks)

    metadata = build_index_metadata(
        sources=source_manifest,
        chunk_count=len(chunks),
        vector_count=vector_store.index.ntotal,

    )              
    with log_time("FAISS inex save"):
        save_vector_store_with_metadata(
            vector_store,
            FAISS_INDEX_PATH,
            metadata
        )












      
