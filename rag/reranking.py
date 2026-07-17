from threading import Lock

from sentence_transformers import CrossEncoder

from rag.config import (
    ENABLE_CROSS_ENCODER_RERANKING,
    RERANKER_BATCH_SIZE,
    RERANKER_LOCAL_FILES_ONLY,
    RERANKER_MODEL_NAME,
)
from rag.logging_config import logger, log_time


_reranker = None
_reranker_unavailable = False
_reranker_lock = Lock()


def get_cross_encoder():
    global _reranker, _reranker_unavailable

    if _reranker_unavailable:
        return None

    if _reranker is None:
        with _reranker_lock:
            if _reranker is None:
                try:
                    logger.info("Loading cross-encoder reranker: %s", RERANKER_MODEL_NAME)
                    _reranker = CrossEncoder(
                        RERANKER_MODEL_NAME,
                        local_files_only=RERANKER_LOCAL_FILES_ONLY,
                    )
                except Exception:
                    _reranker_unavailable = True
                    logger.exception(
                        "Cross-encoder unavailable; using lexical reranking fallback"
                    )
                    return None

    return _reranker


def rerank_with_cross_encoder(query, results):
    if not ENABLE_CROSS_ENCODER_RERANKING or not results:
        return None

    reranker = get_cross_encoder()
    if reranker is None:
        return None

    pairs = [[query, item["doc"].page_content or ""] for item in results]
    with log_time("Cross-encoder reranking"):
        scores = reranker.predict(
            pairs,
            batch_size=RERANKER_BATCH_SIZE,
            show_progress_bar=False,
        )

    reranked = []
    for item, score in zip(results, scores):
        updated_item = dict(item)
        updated_item["cross_encoder_score"] = float(score)
        updated_item["rerank_score"] = float(score)
        reranked.append(updated_item)

    return sorted(
        reranked,
        key=lambda item: item["cross_encoder_score"],
        reverse=True,
    )
