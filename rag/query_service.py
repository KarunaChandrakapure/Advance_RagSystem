from pathlib import Path
from threading import Lock

from rag.config import (
    BM25_INDEX_PATH,
    FAISS_INDEX_PATH,
    INDEX_ARTIFACT_MANIFEST_PATH,
    INDEX_METADATA_PATH,
    VERIFY_INDEX_ARTIFACTS,
)
from rag.artifact_integrity import verify_artifact_manifest
from rag.generation import generate_answer
from rag.index_metadata import load_json
from rag.retrieval import advanced_search
from rag.vector_store import faiss_index_exists, load_vector_store


_vector_store = None
_vector_store_lock = Lock()


def get_vector_store(force_reload=False):
    global _vector_store

    ensure_index_ready()
    with _vector_store_lock:
        if force_reload or _vector_store is None:
            _vector_store = load_vector_store(FAISS_INDEX_PATH)
        return _vector_store


def reload_vector_store():
    get_vector_store(force_reload=True)
    return {"status": "reloaded"}


def get_index_metadata():
    return load_json(INDEX_METADATA_PATH) or {}


def get_index_health():
    metadata = get_index_metadata()
    faiss_ready = faiss_index_exists(FAISS_INDEX_PATH)
    bm25_ready = Path(BM25_INDEX_PATH).exists()
    artifact_verification = verify_artifact_manifest()
    indexed_sources = [
        source.get("file_name") or source.get("source")
        for source in metadata.get("sources", [])
    ]
    artifacts_ready = (
        artifact_verification["verified"]
        if VERIFY_INDEX_ARTIFACTS
        else True
    )

    return {
        "status": "ok" if faiss_ready and bm25_ready and artifacts_ready else "not_ready",
        "faiss_ready": faiss_ready,
        "bm25_ready": bm25_ready,
        "metadata_ready": bool(metadata),
        "artifact_manifest_ready": artifact_verification["manifest_present"],
        "artifacts_verified": artifact_verification["verified"],
        "artifact_verification_required": VERIFY_INDEX_ARTIFACTS,
        "index_path": FAISS_INDEX_PATH,
        "bm25_index_path": BM25_INDEX_PATH,
        "metadata_path": INDEX_METADATA_PATH,
        "artifact_manifest_path": INDEX_ARTIFACT_MANIFEST_PATH,
        "index_version": metadata.get("index_version"),
        "pipeline_version": metadata.get("pipeline_version"),
        "embedding_model": metadata.get("embedding_model"),
        "chunk_count": metadata.get("chunk_count"),
        "vector_count": metadata.get("vector_count"),
        "source_count": len(indexed_sources),
        "indexed_sources": indexed_sources,
        "sources": metadata.get("sources", []),
        "artifact_integrity": artifact_verification,
    }


def ensure_index_ready():
    health = get_index_health()
    if health["status"] != "ok":
        raise FileNotFoundError(
            "RAG index is not ready. Run `python .\\index_documents.py` first."
        )


def summarize_result(item):
    doc = item["doc"] if isinstance(item, dict) else item
    metadata = doc.metadata or {}

    return {
        "chunk_id": metadata.get("chunk_id"),
        "document_id": metadata.get("document_id"),
        "file_name": metadata.get("file_name"),
        "source": metadata.get("source"),
        "page": metadata.get("page"),
        "page_start": metadata.get("page_start"),
        "page_end": metadata.get("page_end"),
        "heading": metadata.get("heading"),
        "section_path": metadata.get("section_path"),
        "context_type": metadata.get("context_type"),
        "ocr_error_count": metadata.get("ocr_error_count"),
        "ocr_skipped_count": metadata.get("ocr_skipped_count"),
        "retrieval_types": item.get("retrieval_types", []) if isinstance(item, dict) else [],
        "dense_score": item.get("dense_score") if isinstance(item, dict) else None,
        "keyword_score": item.get("keyword_score") if isinstance(item, dict) else None,
        "final_score": item.get("final_score") if isinstance(item, dict) else None,
        "rerank_score": item.get("rerank_score") if isinstance(item, dict) else None,
        "cross_encoder_score": (
            item.get("cross_encoder_score") if isinstance(item, dict) else None
        ),
        "preview": (doc.page_content or "")[:500],
    }


def answer_query(query, filters=None, top_k=None, include_sources=True):
    query = (query or "").strip()
    if not query:
        raise ValueError("query must not be empty")

    vector_store = get_vector_store()
    search_kwargs = {"filters": filters}
    if top_k is not None:
        search_kwargs["top_k"] = top_k

    results = advanced_search(vector_store, query, **search_kwargs)
    answer = generate_answer(query, results)

    response = {
        "query": query,
        "answer": answer,
        "retrieved_count": len(results),
    }

    if include_sources:
        response["sources"] = [summarize_result(item) for item in results]

    return response
