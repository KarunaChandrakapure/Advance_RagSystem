import re

from rag.config import (
    DENSE_TOP_K,
    ENABLE_HYBRID_RETRIEVAL,
    ENABLE_PARENT_CONTEXT,
    ENABLE_QUERY_REWRITE,
    ENABLE_RERANKING,
    FINAL_TOP_K,
    KEYWORD_TOP_K,
    QUERY_REWRITE_DOMAIN,
)
from rag.keyword_retrieval import keyword_search
from rag.logging_config import logger, log_time
from rag.parent_context import expand_with_parent_context
from rag.retrieval_filters import filter_documents
from rag.query_rewriting import rewrite_query
from rag.reranking import rerank_with_cross_encoder


def dense_search(vector_store, query, top_k=DENSE_TOP_K, filters=None):
    with log_time("Dense vector retrieval"):
        results = vector_store.similarity_search_with_score(query, k=top_k)

    docs = []
    for doc, score in results:
        docs.append(
            {
                "doc": doc,
                "score": float(score),
                "retrieval_type": "dense",
            }
        )

    if filters:
        filtered_documents = filter_documents(
            [item["doc"] for item in docs],
            filters,
        )
        allowed_chunk_ids = {
            doc.metadata.get("chunk_id")
            for doc in filtered_documents
        }

        docs = [
            item
            for item in docs
            if item["doc"].metadata.get("chunk_id") in allowed_chunk_ids
        ]

    logger.info("Dense retrieval returned %d document(s)", len(docs))
    return docs


def normalize_dense_score(distance):
    return 1 / (1 + max(float(distance), 0.0))


def normalize_keyword_score(score):
    score = float(score)
    return score / (score + 1)


def merge_results(dense_results, keyword_results):
    merged = {}

    for item in dense_results:
        doc = item["doc"]
        chunk_id = doc.metadata.get("chunk_id")

        if not chunk_id:
            continue

        merged.setdefault(
            chunk_id,
            {
                "doc": doc,
                "dense_score": 0,
                "keyword_score": 0,
                "retrieval_types": set(),
            },
        )

        merged[chunk_id]["dense_score"] = max(
            merged[chunk_id]["dense_score"],
            normalize_dense_score(item["score"]),
        )
        merged[chunk_id]["retrieval_types"].add("dense")

    for item in keyword_results:
        doc = item["doc"]
        chunk_id = doc.metadata.get("chunk_id")

        if not chunk_id:
            continue

        merged.setdefault(
            chunk_id,
            {
                "doc": doc,
                "dense_score": 0,
                "keyword_score": 0,
                "retrieval_types": set(),
            },
        )

        merged[chunk_id]["keyword_score"] = max(
            merged[chunk_id]["keyword_score"],
            normalize_keyword_score(item["score"]),
        )
        merged[chunk_id]["retrieval_types"].add("keyword")

    merged_results = []
    for item in merged.values():
        item["final_score"] = (
            0.70 * item["dense_score"]
            + 0.30 * item["keyword_score"]
        )
        item["retrieval_types"] = sorted(item["retrieval_types"])
        merged_results.append(item)

    return sorted(
        merged_results,
        key=lambda item: item["final_score"],
        reverse=True,
    )


def lexical_overlap_score(query, text):
    query_terms = set(re.findall(r"\b\w+\b", query.lower()))
    text_terms = set(re.findall(r"\b\w+\b", text.lower()))

    if not query_terms:
        return 0

    return len(query_terms & text_terms) / len(query_terms)


def rerank_results(query, results):
    reranked = []

    for item in results:
        lexical_score = lexical_overlap_score(
            query,
            item["doc"].page_content,
        )
        updated_item = dict(item)
        updated_item["rerank_score"] = (
            0.85 * item["final_score"]
            + 0.15 * lexical_score
        )
        reranked.append(updated_item)

    return sorted(
        reranked,
        key=lambda item: item["rerank_score"],
        reverse=True,
    )


def expand_results_with_parent_context(results):
    docs = [item["doc"] for item in results]
    expanded_docs = expand_with_parent_context(docs)

    expanded_results = []
    for item, original_doc, doc in zip(results, docs, expanded_docs):
        updated_item = dict(item)
        updated_item["retrieved_doc"] = original_doc
        updated_item["parent_doc"] = doc
        updated_item["doc"] = doc
        expanded_results.append(updated_item)

    return expanded_results


def advanced_search(vector_store, query, filters=None, top_k=FINAL_TOP_K):
    rewritten_query = (
        rewrite_query(query, domain=QUERY_REWRITE_DOMAIN)
        if ENABLE_QUERY_REWRITE
        else query
    )
    search_queries = list(dict.fromkeys([query, rewritten_query]))
    logger.info("Retrieval queries: %s", search_queries)

    dense_results = []
    for search_query in search_queries:
        dense_results.extend(
            dense_search(
                vector_store=vector_store,
                query=search_query,
                top_k=DENSE_TOP_K,
                filters=filters,
            )
        )

    keyword_results = []
    if ENABLE_HYBRID_RETRIEVAL:
        for search_query in search_queries:
            keyword_results.extend(
                keyword_search(query=search_query, top_k=KEYWORD_TOP_K)
            )

    if ENABLE_HYBRID_RETRIEVAL:
        results = merge_results(dense_results, keyword_results)
    else:
        results = [
            {
                "doc": item["doc"],
                "dense_score": normalize_dense_score(item["score"]),
                "keyword_score": 0,
                "final_score": normalize_dense_score(item["score"]),
                "retrieval_types": ["dense"],
            }
            for item in dense_results
        ]

    candidate_limit = max(top_k * 3, top_k)
    results = results[:candidate_limit]

    if ENABLE_RERANKING:
        cross_encoder_results = rerank_with_cross_encoder(query, results)
        results = cross_encoder_results or rerank_results(query, results)

    results = results[:top_k]

    if ENABLE_PARENT_CONTEXT:
        results = expand_results_with_parent_context(results)

    logger.info("Advanced retrieval returned %d document(s)", len(results))
    return results
