import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv:
    load_dotenv()


def env_int(name, default, min_value=None, max_value=None):
    raw_value = os.getenv(name)
    if raw_value is None or raw_value == "":
        return default

    try:
        value = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {raw_value!r}") from error

    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")

    return value


def env_bool(name, default):
    raw_value = os.getenv(name)
    if raw_value is None or raw_value == "":
        return default

    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False

    raise ValueError(f"{name} must be a boolean value, got {raw_value!r}")


# Keep one-file path for quick experiments, but use PDF_INPUT_PATHS for indexing.
PDF_PATH = Path("folders/scanned_pdf.pdf")
PDF_INPUT_PATHS = [Path("folders")]

FAISS_INDEX_PATH = "faiss_index"
CHUNKS_DEBUG_PATH = "chunks_files/heading_chunking.json"
INGESTION_MANIFEST_PATH = "faiss_index/ingestion_manifest.json"
PIPELINE_VERSION = "phase7-advanced-retrieval-v2-page-aware"

EMBEDDING_MODEL_CANDIDATES = {
    "mini": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
    "bge-base": "BAAI/bge-base-en-v1.5",
    "e5-base": "intfloat/e5-base-v2",
}
EMBEDDING_MODEL_NAME = EMBEDDING_MODEL_CANDIDATES["mini"]
EMBEDDING_BATCH_SIZE = 64
EMBEDDING_CACHE_PATH = "embedding_cache/embeddings.sqlite3"
NORMALIZE_EMBEDDINGS = True
HUGGINGFACE_LOCAL_FILES_ONLY = env_bool("RAG_HF_LOCAL_FILES_ONLY", True)

if HUGGINGFACE_LOCAL_FILES_ONLY:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

LLM_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
LLM_MAX_NEW_TOKENS = 600
MAX_CONTEXT_TOKENS = 1400
MAX_SOURCE_CHUNKS = 4
MAX_SOURCE_CHUNK_CHARS = 1200
MIN_CONTEXT_CHARS = 120
ANSWER_NOT_FOUND_MESSAGE = "Not found in document."

PARENT_SECTIONS_PATH = "chunks_files/parent_sections.json"
CHILD_CHUNKS_PATH = "chunks_files/child_chunks.json"
CHILD_CHUNK_TOKENS = 350
MIN_CHILD_CHUNK_TOKENS = 80
PARENT_CHUNK_TOKENS = 1400

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 250
TOP_K = 3

OCR_MIN_TEXT_CHARS = env_int("RAG_OCR_MIN_TEXT_CHARS", 40, min_value=0)
OCR_DPI = env_int("RAG_OCR_DPI", 300, min_value=72)
OCR_DEVICE = os.getenv("RAG_OCR_DEVICE", "cpu")
OCR_ENABLED = env_bool("RAG_ENABLE_OCR", True)
OCR_MAX_PAGES_PER_DOCUMENT = env_int("RAG_OCR_MAX_PAGES_PER_DOCUMENT", 25, min_value=0)

INDEX_METADATA_PATH = "faiss_index/index_metadata.json"
INDEX_VERSION = "faiss-v1"
INDEX_ARTIFACT_MANIFEST_PATH = "faiss_index/artifact_manifest.json"
INDEX_ARTIFACT_MANIFEST_VERSION = "index-artifacts-v1"
VERIFY_INDEX_ARTIFACTS = env_bool("RAG_VERIFY_INDEX_ARTIFACTS", True)

DENSE_TOP_K = env_int("RAG_DENSE_TOP_K", 8, min_value=1)
KEYWORD_TOP_K = env_int("RAG_KEYWORD_TOP_K", 8, min_value=1)
FINAL_TOP_K = env_int("RAG_FINAL_TOP_K", 4, min_value=1)

ENABLE_HYBRID_RETRIEVAL = env_bool("RAG_ENABLE_HYBRID_RETRIEVAL", True)
ENABLE_RERANKING = env_bool("RAG_ENABLE_RERANKING", True)
ENABLE_PARENT_CONTEXT = env_bool("RAG_ENABLE_PARENT_CONTEXT", True)

BM25_INDEX_PATH = "faiss_index/bm25_index.json"

EVALUATION_DATASET_PATH = "evaluation/eval_dataset.json"
EVALUATION_REPORT_PATH = "evaluation/eval_report.json"

API_HOST = os.getenv("RAG_API_HOST", "127.0.0.1")
API_PORT = env_int("RAG_API_PORT", 8000, min_value=1, max_value=65535)

LOG_LEVEL = os.getenv("RAG_LOG_LEVEL", "INFO").upper()
LOG_FORMAT = os.getenv("RAG_LOG_FORMAT", "text").lower()
LOG_FILE = os.getenv("RAG_LOG_FILE", "rag_pipeline.log")
REQUEST_ID_HEADER = os.getenv("RAG_REQUEST_ID_HEADER", "X-Request-ID")

HUGGING_LOCAL_FILES_ONLY = env_bool("RAG_HF_LOCAL_FILES_ONLY",True)
if HUGGING_LOCAL_FILES_ONLY:
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
RERANKER_MODEL_NAME = os.getenv(
    "RAG_RERANKER_MODEL_NAME", "models/ms-marco-MiniLM-L-6-v2"
)
ENABLE_CROSS_ENCODER_RERANKING = env_bool(
    "RAG_ENABLE_CROSS_ENCODER_RERANKING",True,
)

RERANKER_LOCAL_FILES_ONLY = env_bool(
    "RAG_RERANKER_LOCAL_FILES_ONLY", HUGGINGFACE_LOCAL_FILES_ONLY,
)

RERANKER_BATCH_SIZE = env_int("RAG_RERANKER_BATCH_SIZE",16,min_value =1)

ENABLE_QUERY_REWRITE = env_bool("RAG_ENABLE_QUERY_REWRITE",True)
QUERY_REWRITE_DOMAIN = os.getenv("RAG_QUERY_REWRITE_DOMAIN", "").strip().lower() or None
