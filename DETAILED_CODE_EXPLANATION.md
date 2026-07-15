# Detailed Code Explanation

This document explains the RAG project in simple language. It covers the purpose, execution flow, file responsibilities, function responsibilities, risky operations, configuration values, and testing steps.

The phrase "line-by-line" is handled as "statement-by-statement intent": imports, constants, functions, branches, writes, and side effects are explained without copying the whole code into this document.

## 1. Overall Purpose

This project builds a local Retrieval-Augmented Generation system over PDF documents.

In simple language:

1. Put PDF files in `folders/`.
2. The system reads the PDFs.
3. If a page has little text, it can use OCR.
4. The extracted text is cleaned.
5. The cleaned text is split into parent sections and smaller child chunks.
6. Chunks are embedded using a HuggingFace embedding model.
7. Chunks are stored in FAISS for vector search and BM25 for keyword search.
8. A user asks a question.
9. The system retrieves relevant chunks.
10. The answer generator answers only from those chunks and includes citations.

The goal is not just a demo RAG pipeline. The code is moving toward a production-style pipeline with:

- multi-PDF support
- OCR fallback
- text cleaning
- metadata tracking
- parent-child chunks
- embedding cache
- FAISS artifact integrity checks
- BM25 keyword search
- hybrid retrieval
- source citations
- evaluation checks
- diagnostics
- API service layer
- dry-run commands

## 2. High-Level Execution Flow

### Indexing Flow

Run:

```powershell
python .\index_documents.py
```

Flow:

1. `index_documents.py` loads configuration from `rag/config.py`.
2. It resolves PDF paths from `PDF_INPUT_PATHS`.
3. It builds a source manifest using file path, file name, file hash, size, and modified time.
4. It checks whether the current FAISS/BM25 index is still valid.
5. If valid, it loads the existing FAISS index.
6. If stale or missing, it reads PDFs through `rag/ingestion.py`.
7. Text is cleaned through `rag/text_cleaning.py`.
8. Documents are chunked through `rag/chunking.py`.
9. BM25 records are saved through `rag/keyword_retrieval.py`.
10. FAISS index is built through `rag/vector_store.py`.
11. Index metadata is saved through `rag/index_metadata.py`.
12. Artifact hashes are saved through `rag/artifact_integrity.py`.

Dry run:

```powershell
python .\index_documents.py --dry-run
```

This shows whether the index would rebuild but does not write files.

### Query Flow

Run:

```powershell
python .\query_index.py
```

Flow:

1. `query_index.py` calls `answer_query()` from `rag/query_service.py`.
2. `query_service.py` checks whether FAISS, BM25, metadata, and artifact hashes are ready.
3. It loads FAISS once per process.
4. `rag/retrieval.py` runs dense vector search.
5. `rag/keyword_retrieval.py` runs BM25 keyword search.
6. Dense and keyword results are merged and reranked.
7. Parent context is added through `rag/parent_context.py`.
8. `rag/generation.py` formats source blocks and creates an answer.
9. The final answer includes `Sources Used` and `Source Chunks`.

### API Flow

Run:

```powershell
python .\run_api.py
```

Flow:

1. `run_api.py` starts Uvicorn.
2. Uvicorn loads `rag.api:app`.
3. API endpoints call `rag/query_service.py`.
4. `/health` reports readiness.
5. `/metadata` returns index metadata.
6. `/query` returns an answer.
7. `/reload` reloads the FAISS index in memory.

### Evaluation Flow

Run:

```powershell
python .\evaluate_rag.py --with-generation
```

Flow:

1. Loads evaluation cases from `evaluation/eval_dataset.json`.
2. Loads indexed source metadata.
3. Skips cases whose expected PDF is not indexed.
4. Runs retrieval for each case.
5. Optionally runs generation.
6. Checks expected source, expected context, expected answer, and citations.
7. Writes `evaluation/eval_report.json` unless `--dry-run` is used.

### Diagnostics Flow

Run:

```powershell
python .\diagnose_rag.py
```

Flow:

1. Checks FAISS files.
2. Checks BM25 file.
3. Checks index metadata.
4. Checks artifact manifest.
5. Compares PDFs on disk against indexed PDFs.
6. Runs PDF preflight without OCR.
7. Summarizes latest evaluation report.
8. Prints recommended actions.

## 3. Root Files

### `.env.example`

Purpose:

Shows environment variables that can be copied into `.env`.

Important values:

- `RAG_API_HOST`: API bind host.
- `RAG_API_PORT`: API port.
- `RAG_LOG_LEVEL`: log level.
- `RAG_LOG_FORMAT`: `text` or `json`.
- `RAG_ENABLE_OCR`: enables/disables OCR.
- `RAG_OCR_DEVICE`: PaddleOCR device, such as `cpu` or `gpu:0`.
- `RAG_OCR_MAX_PAGES_PER_DOCUMENT`: OCR budget per PDF.
- `RAG_VERIFY_INDEX_ARTIFACTS`: verifies FAISS/BM25 artifact hashes.
- `RAG_HF_LOCAL_FILES_ONLY`: avoids internet calls during model loading.

Why it exists:

Production code should not hardcode runtime behavior. This file documents what can change per environment.

### `.gitignore`

Purpose:

Keeps generated files, indexes, logs, caches, virtual environments, PDFs, and secrets out of Git.

Important detail:

`.env` is ignored, but `.env.example` is intentionally allowed because it is documentation, not a secret.

### `requirements.txt`

Purpose:

Lists Python packages needed for PDF extraction, OCR, embeddings, vector search, retrieval, API, and model loading.

Risk:

Some packages are heavy, especially `torch`, `transformers`, `paddleocr`, `paddlepaddle`, and `faiss-cpu`.

### `README.md`

Purpose:

Main project progress log and operational guide.

This new document is more code-focused than `README.md`.

## 4. Root Scripts

### `index_documents.py`

Purpose:

Builds or loads the local index.

Main imports:

- `argparse`: handles `--dry-run`.
- `Path`: checks file existence.
- `rag.config`: loads paths and runtime flags.
- `rag.ingestion`: reads PDFs and calculates hashes.
- `rag.chunking`: creates parent-child chunks.
- `rag.keyword_retrieval`: saves BM25 records.
- `rag.vector_store`: builds/loads/saves FAISS.
- `rag.index_metadata`: checks index freshness.
- `rag.artifact_integrity`: verifies artifact hashes.
- `rag.preflight`: prints dry-run corpus cost.

Functions:

`parse_args()`

- Input: command-line arguments.
- Output: parsed namespace with `dry_run`.
- Side effects: none.
- Why: keeps CLI parsing separate from indexing logic.

`index_state(source_manifest)`

- Input: source manifest for current PDFs.
- Output: dictionary containing index freshness, old metadata, BM25 existence, artifact verification status.
- Side effects: reads index metadata and artifact manifest.
- Why: centralizes the "is rebuild needed?" decision.

`print_dry_run(source_manifest, state)`

- Input: current source manifest and index state.
- Output: printed dry-run report.
- Side effects: reads PDFs through preflight, prints to terminal.
- Why: shows what indexing would do before expensive writes.

`rebuild_index()`

- Input: none directly; uses config.
- Output: FAISS vector store object.
- Side effects:
  - reads PDFs
  - may run OCR
  - writes chunk JSON files
  - writes BM25 JSON
  - writes FAISS index files
  - writes index metadata
  - writes artifact manifest
  - writes logs
- Why: this is the full indexing path.

`main()`

- Input: command-line args.
- Output: loaded or rebuilt vector store, or `None` for dry run.
- Side effects: orchestrates index checking, loading, rebuilding, or printing.
- Why: script entrypoint.

Risk:

This script can be expensive and writes multiple files. Use `--dry-run` first when PDFs change.

### `query_index.py`

Purpose:

Simple local query runner.

Current behavior:

```python
from rag.query_service import answer_query
query = "What is the selection process ?"
response = answer_query(query)
print(response["answer"])
```

Line intent:

- Import `answer_query`: reuse the same logic as the API.
- Set `query`: hardcoded test question.
- Call `answer_query`: performs retrieval and answer generation.
- Print answer: displays final answer with sources.

Inputs:

- Hardcoded query string.

Outputs:

- Printed answer.

Side effects:

- Loads FAISS.
- Reads BM25 and parent context files.
- May write embedding cache if query embedding is not cached.
- May load local HuggingFace model if LLM fallback is needed.

Why it exists:

Quick manual test without starting the API.

### `run_api.py`

Purpose:

Starts the FastAPI app with Uvicorn.

Line intent:

- Import `uvicorn`.
- Import `API_HOST` and `API_PORT`.
- If executed directly, call `uvicorn.run("rag.api:app", ...)`.

Inputs:

- Environment variables for host/port.

Outputs:

- Running HTTP server.

Side effects:

- Opens a local network port.

Risk:

Do not bind to `0.0.0.0` in production without authentication and network controls.

### `evaluate_rag.py`

Purpose:

Runs regression checks for retrieval and optional generation.

Functions:

`parse_args()`

- Handles `--with-generation`, `--top-k`, and `--dry-run`.

`run_evaluation(with_generation=False, top_k=None, save_report=True)`

- Input: whether to run generation, optional top-k override, whether to write report.
- Output: evaluation report dictionary.
- Side effects:
  - loads FAISS
  - reads evaluation dataset
  - reads metadata
  - writes evaluation report unless dry-run
- Why: reusable by `check_rag.py`.

`print_report(report, saved=True)`

- Input: report dictionary.
- Output: printed summary.
- Side effects: terminal output only.

`main()`

- Parses args, runs evaluation, prints report.

Risk:

`--with-generation` may load TinyLlama and take time.

### `diagnose_rag.py`

Purpose:

Prints operational health of corpus, index, artifacts, preflight, and evaluation.

Functions:

`parse_args()`

- Handles `--json` and `--fail-on-warning`.

`print_bool(name, value)`

- Small helper to print yes/no values.

`print_source_list(title, sources)`

- Prints file names in a list.

`print_report(report)`

- Prints the full diagnostics report.

`main()`

- Builds diagnostics and prints JSON or text.
- Exits with code `1` if `--fail-on-warning` is used and status is not `ok`.

Side effects:

- Reads index files, metadata, PDFs, evaluation report.
- No writes.

### `preflight_corpus.py`

Purpose:

Analyzes PDFs before indexing without OCR.

Functions:

`parse_args()`

- Handles `--json` and `--include-pages`.

`print_report(report)`

- Prints PDF count, page count, OCR candidate count, and per-PDF summary.

`main()`

- Runs `analyze_corpus()` and prints text or JSON.

Side effects:

- Reads PDFs.
- No OCR.
- No writes.

Why:

Lets you estimate indexing cost safely before launching PaddleOCR.

### `seal_index.py`

Purpose:

Creates or previews the artifact manifest for index files.

Functions:

`parse_args()`

- Handles `--dry-run`.

`main()`

- Builds the artifact manifest.
- If dry-run, only previews it.
- If normal, writes `faiss_index/artifact_manifest.json`.

Risk:

Sealing is trust-on-first-use. Only seal an index you trust.

### `check_rag.py`

Purpose:

One command for production sanity checks.

Functions:

`parse_args()`

- Handles `--with-generation`, `--fail-on-warning`, and `--dry-run`.

`compile_project()`

- Compiles Python files to catch syntax errors.
- Side effect: may create `.pyc` files.

`evaluation_passed(report)`

- Checks if all evaluated cases passed.

`main()`

- Runs syntax check, diagnostics, and evaluation.
- Exits non-zero on failure.

Why:

Useful before commits, deployments, or rebuilds.

### `compare_embeddings.py`

Purpose:

Compares embedding models on sample queries.

Risk:

May download HuggingFace models if not cached and offline mode is disabled.

## 5. `rag/config.py`

Purpose:

Central configuration.

Important functions:

`env_int(name, default, min_value=None, max_value=None)`

- Reads integer env var.
- Validates type and min/max.
- Raises `ValueError` on invalid input.

`env_bool(name, default)`

- Reads boolean env var.
- Accepts `true/false`, `yes/no`, `1/0`, `on/off`.
- Raises `ValueError` for invalid values.

Important values:

- `PDF_INPUT_PATHS`: where PDFs are read from.
- `FAISS_INDEX_PATH`: where FAISS files are stored.
- `EMBEDDING_MODEL_NAME`: embedding model.
- `EMBEDDING_CACHE_PATH`: SQLite embedding cache.
- `HUGGINGFACE_LOCAL_FILES_ONLY`: offline model mode.
- `LLM_MODEL_NAME`: TinyLlama fallback model.
- `MAX_CONTEXT_TOKENS`: context budget.
- `OCR_ENABLED`: enables OCR.
- `OCR_MAX_PAGES_PER_DOCUMENT`: OCR budget.
- `INDEX_ARTIFACT_MANIFEST_PATH`: artifact manifest path.
- `VERIFY_INDEX_ARTIFACTS`: protects FAISS load.
- `DENSE_TOP_K`, `KEYWORD_TOP_K`, `FINAL_TOP_K`: retrieval sizes.
- `API_HOST`, `API_PORT`: service binding.
- `LOG_LEVEL`, `LOG_FORMAT`, `LOG_FILE`: logging config.

Side effects:

- Loads `.env` if `python-dotenv` is available.
- Sets `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` if local-only mode is enabled.

## 6. `rag/logging_config.py`

Purpose:

Central logging setup with request IDs.

Functions/classes:

`get_request_id()`

- Returns current request ID from context.

`set_request_id(request_id)`

- Sets request ID for current context.
- Returns token for reset.

`reset_request_id(token)`

- Restores previous request ID.

`RequestIdFilter`

- Adds `request_id` to every log record.

`JsonFormatter`

- Converts log records into JSON.

`build_formatter()`

- Chooses text or JSON logging.

`build_handlers()`

- Builds file and stream handlers.
- Creates log directory if needed.

`log_time(process_name)`

- Context manager that logs start/end duration.

Side effects:

- Configures root logging with `force=True`.
- Writes logs to `LOG_FILE`.

## 7. `rag/ingestion.py`

Purpose:

Reads PDFs and extracts page-level text plus metadata.

Key functions:

`resolve_pdf_paths(input_paths)`

- Input: files or directories.
- Output: sorted PDF paths.

`calculate_file_hash(file_path)`

- Input: file path.
- Output: SHA-256 hash.
- Side effect: reads file bytes.

`create_document_id(file_path, file_hash)`

- Output: stable ID from file stem and hash prefix.

`clean_text(text)`

- Normalizes raw extracted text.

`is_formula_like(line)`

- Detects math/formula-like short lines.

`normalize_stack_fractions(text)`

- Currently returns text unchanged.
- Placeholder for future formula normalization.

`extract_formula_blocks(text)`

- Wraps formula-like blocks in markers.

`extract_tables_from_page(page)`

- Uses `pdfplumber` table extraction.
- Output: table text blocks.

`detect_visual_content(pdf_path, page_index)`

- Uses PyMuPDF to count images/drawings.
- Output: visual notes string.

`get_paddle_ocr()`

- Lazily creates PaddleOCR model.
- Heavy side effect: loads OCR model.

`get_box_position(box)`

- Normalizes OCR box coordinates for sorting.

`extract_text_from_paddle_results(result, min_score=0.45)`

- Parses PaddleOCR output.
- Filters low-confidence lines.
- Returns text, average confidence, line count.

`ocr_pdf_page_with_paddle(pdf_path, page_index, dpi=OCR_DPI)`

- Renders a PDF page to temp PNG.
- Runs PaddleOCR.
- Deletes temp PNG.

`get_visual_metadata(pdf_path, page_index)`

- Returns image/drawing counts.

`read_documents_from_paths(input_paths)`

- Reads all PDFs into page records.

`read_text_from_pdf(pdf_path)`

- Main PDF ingestion.
- For each page:
  - extracts embedded text
  - checks if OCR is needed
  - respects OCR enable/budget config
  - extracts tables/formulas/visual notes
  - stores metadata
  - cleans pages at end

Risk:

OCR is heavy. Temp files are created/deleted. Some PDFs can be slow.

## 8. `rag/text_cleaning.py`

Purpose:

Cleans extracted page text before chunking.

Functions:

`normalize_whitespace(text)`

- Collapses spaces/tabs and excessive blank lines.

`fix_hyphenation(text)`

- Joins words split across lines with hyphenation.

`is_page_number_line(line)`

- Detects standalone page numbers.

`looks_like_ocr_garbage(line)`

- Detects low-quality OCR noise.

`split_protected_blocks(text)`

- Keeps table/formula blocks safe during cleaning.

`clean_normal_text(text)`

- Cleans normal prose lines.

`clean_page_text(text)`

- Cleans page text while preserving protected blocks.

`get_top_bottom_lines(text, top_n=3, bottom_n=3)`

- Extracts candidate header/footer lines.

`find_repeated_headers_footers(documents, min_repetition=2)`

- Finds repeated top/bottom lines across pages.

`remove_repeated_headers_footers(text, repeated_lines)`

- Removes repeated header/footer lines.

`normalize_for_dedup(text)`

- Normalizes paragraphs for dedup comparison.

`deduplicate_paragraphs(text, seen_paragraphs)`

- Removes repeated paragraphs.

`clean_document_pages(documents)`

- Full cleaning flow for all page records.

## 9. `rag/chunking.py`

Purpose:

Builds parent sections and child chunks.

Functions:

`count_tokens(text)`

- Approximate token count via regex.

`parse_heading(line)`

- Detects numbered headings such as `1.2 Scope`.

`is_section_heading(line)`

- Boolean wrapper around `parse_heading`.

`update_heading_stack(heading_stack, heading)`

- Maintains heading hierarchy.

`get_section_path(heading_stack)`

- Converts heading stack into a section path string.

`start_parent_section(doc, heading, section_path)`

- Creates parent section metadata.

`update_parent_metadata(section, doc)`

- Merges page/type/OCR/table/visual counts.

`get_adaptive_overlap(token_count)`

- Chooses overlap size based on text length.

`split_text_by_tokens(text, max_tokens)`

- Splits long text into overlapping child chunks.

`build_parent_sections(documents)`

- Groups cleaned pages into larger parent sections.

`build_child_chunks(parent_sections)`

- Splits parent sections into retrieval chunks.

`chunk_documents(documents)`

- Full chunking entrypoint.
- Writes parent sections, child chunks, debug chunks.

`make_json_safe(item)`, `save_json(...)`, `save_chunks_to_file(...)`

- Helpers for JSON debug output.

Side effects:

- Writes files in `chunks_files/`.

## 10. `rag/embeddings.py`

Purpose:

Provides a LangChain-compatible embedding class with SQLite caching.

Functions/classes:

`hash_text(text)`

- SHA-256 hash of text.

`CacheHuggingFaceEmbeddings`

- Wraps HuggingFace embeddings.
- Reads/writes SQLite cache.

Important methods:

- `__init__`: stores config and creates cache table.
- `_get_embedding_model`: lazy-loads HuggingFace model.
- `_connect`: opens SQLite connection.
- `_init_cache`: creates cache table.
- `_get_cached_vectors`: reads cached vectors.
- `_save_vectors`: writes vectors.
- `embed_documents`: returns cached or newly computed embeddings.
- `embed_query`: embeds one query.
- `__call__`: compatibility wrapper.

Risk:

If query text is not cached, model loading may occur.

## 11. `rag/vector_store.py`

Purpose:

Builds, saves, and loads FAISS vector store.

Functions:

`faiss_index_exists(path)`

- Checks for `index.faiss` and `index.pkl`.

`load_vector_store(path)`

- Verifies artifact manifest if enabled.
- Loads FAISS.
- Risk: FAISS local load uses pickle; manifest reduces risk.

`save_vector_store_with_metadata(vector_store, path, metadata)`

- Saves FAISS files.
- Saves metadata.
- Saves artifact manifest.

`create_embeddings(chunks)`

- Manually embeds chunks.
- Not needed for `FAISS.from_documents`, but kept as helper.

`store_data_to_vectordb(chunks)`

- Converts chunks to LangChain `Document`.
- Builds FAISS index.

`save_vector_store(vector_store, path)`

- Saves FAISS only.

## 12. Retrieval Modules

### `rag/keyword_retrieval.py`

Purpose:

BM25 keyword search.

Functions:

- `tokenize`: lowercases and tokenizes text.
- `save_bm25_index`: writes BM25 records as JSON.
- `load_bm25_records`: reads BM25 JSON.
- `keyword_search`: ranks records with BM25 and returns Documents.

### `rag/retrieval.py`

Purpose:

Advanced hybrid retrieval.

Functions:

- `dense_search`: FAISS similarity search.
- `normalize_dense_score`: converts FAISS distance to similarity-like score.
- `normalize_keyword_score`: normalizes BM25.
- `merge_results`: deduplicates by `chunk_id` and combines scores.
- `lexical_overlap_score`: simple query/text term overlap.
- `rerank_results`: lightweight reranking.
- `expand_results_with_parent_context`: swaps child doc with parent context while preserving retrieved child.
- `advanced_search`: full retrieval orchestration.

### `rag/retrieval_filters.py`

Purpose:

Metadata filtering.

Functions:

- `metadata_matches`: checks if metadata matches filters.
- `filter_documents`: filters list of documents.

### `rag/parent_context.py`

Purpose:

Loads parent sections and expands child chunks.

Functions:

- `load_parent_sections`: reads `parent_sections.json`.
- `expand_with_parent_context`: replaces child text with parent text when available.

## 13. `rag/generation.py`

Purpose:

Builds context and answers questions from retrieved sources.

Important constants:

- `ANSWER_PROMPT`: strict grounded QA prompt.
- `STOPWORDS`: removes weak terms from overlap scoring.

Functions:

`get_hf_pipeline()`

- Explicitly loads local tokenizer/model and builds text-generation pipeline.

`get_llm()`

- Wraps pipeline in LangChain `HuggingFacePipeline`.

`count_tokens(text)`

- Approximate token count.

Document helpers:

- `get_retrieved_document`
- `get_matched_document`
- `get_parent_document`
- `get_retrieval_details`

Metadata helpers:

- `get_page_label`
- `get_source_name`
- `trim_text`
- `normalize_term`
- `get_query_terms`

Scoring/excerpt helpers:

- `score_window`
- `basic_overlap_score`
- `combined_source_text`
- `has_unsupported_preference_query`
- `select_relevant_excerpt`

Context builders:

- `build_source_record`
- `format_context_block`
- `build_context_sources`

Output helpers:

- `clean_model_answer`
- `format_sources_used`
- `format_source_chunks`

Extractive answer helpers:

- `extract_quantity_answer`: deterministic answers for leave/public-holiday quantities.
- `extract_dress_code_answer`: deterministic answers for dress-code questions.

Guardrails:

- `has_sufficient_context`: prevents weak context from going to LLM.
- Preference guard returns not-found if the query asks for a favorite and context does not support that.

Final functions:

- `build_final_answer`: answer + sources + chunks.
- `generate_answer`: full answer flow.

Side effects:

- May load TinyLlama model if extractive answer and guardrails do not resolve the query.

Risk:

Small local LLM may hallucinate. Deterministic extractors reduce that for known policy questions.

## 14. Service And API

### `rag/query_service.py`

Purpose:

Shared service layer for CLI and API.

Functions:

- `get_vector_store`: singleton FAISS loader.
- `reload_vector_store`: reloads FAISS.
- `get_index_metadata`: reads metadata.
- `get_index_health`: returns readiness and artifact verification status.
- `ensure_index_ready`: raises if index is not ready.
- `summarize_result`: compact source summary.
- `answer_query`: validates query, retrieves, generates answer, returns response dict.

Side effects:

- Loads FAISS.
- May load embedding model for uncached query.

### `rag/api.py`

Purpose:

FastAPI application.

Functions/classes:

- `request_logging_middleware`: adds/echoes request ID and logs request duration.
- `QueryRequest`: request schema for `/query`.
- `health`: GET `/health`.
- `metadata`: GET `/metadata`.
- `query`: POST `/query`.
- `reload_index`: POST `/reload`.

Risk:

No authentication. Keep local unless secured.

## 15. Diagnostics, Preflight, Integrity, Evaluation

### `rag/artifact_integrity.py`

Purpose:

Protects local index artifact loading.

Functions:

- `sha256_file`: hash file bytes.
- `project_relative_path`: stores readable manifest paths.
- `index_artifact_paths`: returns files that must be sealed.
- `build_artifact_manifest`: builds manifest dict.
- `save_artifact_manifest`: writes manifest.
- `verify_artifact_manifest`: checks current files against manifest.
- `assert_artifacts_verified`: raises if manifest missing or changed.

### `rag/preflight.py`

Purpose:

Predicts indexing/OCR cost without OCR.

Functions:

- `file_hash`
- `resolve_pdf_paths`
- `normalize_text`
- `classify_page`
- `analyze_pdf`
- `analyze_corpus`
- `preflight_to_json`

### `rag/diagnostics.py`

Purpose:

Builds full health report.

Functions:

- `resolve_configured_pdfs`
- `file_hash`
- `normalize_path`
- `source_record`
- `indexed_source_record`
- `faiss_files_ready`
- `index_config_current`
- `compare_sources`
- `summarize_evaluation_report`
- `build_diagnostics_report`
- `recommended_actions`
- `diagnostics_to_json`

### `rag/evaluation.py`

Purpose:

Evaluation helper functions.

Functions:

- `load_eval_dataset`
- `save_eval_report`
- `get_result_documents`
- `collect_context_text`
- `collect_source_names`
- `contains_all`
- `validate_retrieval_case`
- `validate_answer_case`
- `extract_citation_ids`
- `extract_source_ids`
- `validate_citations`
- `summarize_results`

## 16. Metadata And Files

### `rag/index_metadata.py`

Purpose:

Builds and compares source/index metadata.

Functions:

- `utc_now_iso`
- `load_json`
- `save_json`
- `build_source_manifest`
- `build_index_metadata`
- `sources_are_same`
- `index_config_is_same`
- `index_is_current`

Writes:

- JSON metadata files.

## 17. Risky Operations

File writes:

- `chunks_files/*.json`
- `faiss_index/index.faiss`
- `faiss_index/index.pkl`
- `faiss_index/bm25_index.json`
- `faiss_index/index_metadata.json`
- `faiss_index/artifact_manifest.json`
- `embedding_cache/embeddings.sqlite3`
- `evaluation/eval_report.json`
- `rag_pipeline.log`

File deletions:

- Temporary OCR PNGs are deleted with `Path.unlink(missing_ok=True)`.

Model/API/network-like operations:

- HuggingFace model loading.
- PaddleOCR model loading.
- Uvicorn API server.

Security-sensitive operation:

- `FAISS.load_local(... allow_dangerous_deserialization=True)` loads pickle.
- Mitigation: artifact manifest verification.
- Remaining risk: only seal artifacts you trust.

## 18. Important Configuration To Change

Most useful:

```text
RAG_ENABLE_OCR=true
RAG_OCR_DEVICE=cpu
RAG_OCR_MAX_PAGES_PER_DOCUMENT=25
RAG_HF_LOCAL_FILES_ONLY=true
RAG_VERIFY_INDEX_ARTIFACTS=true
RAG_FINAL_TOP_K=4
RAG_LOG_LEVEL=INFO
RAG_LOG_FORMAT=text
```

When first downloading models:

```text
RAG_HF_LOCAL_FILES_ONLY=false
```

After models are cached, switch back:

```text
RAG_HF_LOCAL_FILES_ONLY=true
```

For safer rebuild preview:

```powershell
python .\preflight_corpus.py
python .\index_documents.py --dry-run
```

## 19. Current Known State

At the time this document was created:

- `folders/` can change as PDFs are added.
- Diagnostics should be treated as source of truth.
- If diagnostics says `sources current: no`, rebuild is needed.
- If evaluation skips `attentionallyouneed.pdf`, that means the eval dataset references a PDF not in the current indexed corpus.

## 20. How To Test With A Small Example

1. Put one small PDF in `folders/`.
2. Run preflight:

```powershell
python .\preflight_corpus.py
```

3. Preview indexing:

```powershell
python .\index_documents.py --dry-run
```

4. Build index:

```powershell
python .\index_documents.py
```

5. Check health:

```powershell
python .\diagnose_rag.py
```

6. Ask a question:

```powershell
python .\query_index.py
```

7. Run evaluation without writing:

```powershell
python .\evaluate_rag.py --dry-run
```

8. Run production check:

```powershell
python .\check_rag.py --dry-run
```

9. Start API:

```powershell
python .\run_api.py
```

10. Visit:

```text
http://127.0.0.1:8000/docs
```

## 21. Why We Built It This Way

- Modular files keep each responsibility testable.
- Page metadata makes answers traceable.
- File hashes prevent unnecessary rebuilds.
- OCR budget prevents runaway ingestion.
- Parent-child chunking improves retrieval and final context.
- BM25 + FAISS improves recall.
- Reranking improves precision.
- Artifact integrity makes FAISS pickle loading safer.
- Diagnostics makes stale indexes obvious.
- Dry-run mode reduces accidental expensive writes.
- API layer makes the same logic reusable outside scripts.

## 22. What Still Needs Improvement

- True incremental indexing with upsert/delete.
- Stronger reranker, such as a cross-encoder.
- Better generic extractive answering beyond current special cases.
- API authentication and rate limits.
- Docker/deployment files.
- More evaluation cases for the newly indexed PDFs.
- Better table-aware retrieval and answer formatting.
- Unit tests instead of only script-level checks.
