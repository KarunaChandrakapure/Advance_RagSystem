# Simple RAG Pipeline

This project builds a basic Retrieval-Augmented Generation (RAG) pipeline over a PDF file.

For diagnosed grounding failures and their fixes, see
[RAG Grounding Troubleshooting](RAG_GROUNDING_TROUBLESHOOTING.md).

For the current architecture, configuration, model setup, retrieval flow,
grounding rules, testing, and operations, see
[RAG Implementation Guide](RAG_IMPLEMENTATION_GUIDE.md).

## Pipeline Flow

```text
PDF file
  -> extract text page by page
  -> use PaddleOCR fallback for scanned pages
  -> split text into heading-based chunks
  -> convert chunks into LangChain Document objects
  -> create embeddings with HuggingFaceEmbeddings
  -> store embeddings and documents in FAISS
  -> ask a user query
  -> run advanced retrieval with dense FAISS search and BM25 keyword search
  -> merge, deduplicate, rerank, and expand results with parent sections
  -> pass retrieved context and query to an open-source LLM
  -> generate the final answer
```

## Steps

1. Read the PDF using `pdfplumber`.
2. Extract text from each page and keep page metadata.
3. If a page has little or no embedded text, render it with `PyMuPDF` and run PaddleOCR.
4. Split text into heading-based sections, then split large sections using `RecursiveCharacterTextSplitter`.
5. Convert chunks into LangChain `Document` objects.
6. Store the documents in a FAISS vector database.
7. Search FAISS with a user query to retrieve relevant chunks.
8. Search the BM25 keyword index for lexical matches.
9. Merge dense and keyword results, rerank them, and expand child chunks to parent-section context.
10. Send the retrieved context to an open-source HuggingFace model.
11. Generate an answer using LangChain's prompt and output parser.

## Main Components

- PDF reader: `pdfplumber`
- PDF rendering: `PyMuPDF`
- OCR for scanned PDFs: `PaddleOCR`
- Chunking: heading-based chunking with `RecursiveCharacterTextSplitter` fallback
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Vector database: `FAISS`
- Keyword retrieval: `rank-bm25`
- LLM: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- Orchestration: `LangChain`

## Important Note

`FAISS.from_documents(documents, embedding_model)` creates embeddings internally, so the separate `create_embeddings()` function is not required when using LangChain FAISS.

## Today's Progress

We built and improved a simple RAG pipeline step by step.

### What We Built

```text
PDF
  -> text extraction
  -> chunking
  -> LangChain Document objects
  -> HuggingFace embeddings
  -> FAISS vector store
  -> query retrieval
  -> retrieved context
  -> open-source LLM answer
```

### Fixes And Improvements

- Fixed the embedding list comprehension bug.
- Learned that `FAISS.from_documents(documents, embedding_model)` creates embeddings internally.
- Added logging for query, retrieved chunks, chunk count, token count, retrieval time, and LLM generation time.
- Saved chunk outputs to JSON files so different chunking strategies can be compared.
- Compared recursive chunking, semantic chunking, and heading-based chunking.
- Added PaddleOCR fallback for scanned PDFs that do not contain embedded text.

### Scanned PDF OCR

The salary slip PDF was a scanned document. The old extraction path produced only this chunk:

```text
[IMAGE CONTENT] Page contains 1 image(s).
```

That meant FAISS had no real salary-slip text to retrieve, so answers were inaccurate.

The PDF reader now keeps the normal `pdfplumber` extraction path for text PDFs. When a page has very little extracted text, it renders the page to an image with `PyMuPDF` and reads the image using PaddleOCR. The OCR text is then used as the page text before chunking and indexing.

PaddleOCR device selection is configurable through `RAG_OCR_DEVICE`.

The default is CPU for safer portability:

```powershell
$env:RAG_OCR_DEVICE="cpu"
```

For a CUDA-enabled local machine, it can be set to GPU:

```powershell
$env:RAG_OCR_DEVICE="gpu:0"
```

The ingestion code passes this value into PaddleOCR:

```python
PaddleOCR(
    lang="en",
    use_doc_orientation_classify=True,
    use_doc_unwarping=False,
    use_textline_orientation=True,
    device=OCR_DEVICE,
)
```

The GPU install can be verified with:

```powershell
.\.venv\Scripts\python.exe -c "import paddle; print(paddle.device.is_compiled_with_cuda()); paddle.utils.run_check()"
```

Expected result:

```text
True
PaddlePaddle works well on 1 GPU.
PaddlePaddle is installed successfully!
```

### Chunking Experiments

Recursive chunking was a good baseline, but it split important text across page boundaries.

Semantic chunking did not work well for this PDF. It created many very small chunks and some very large chunks, and retrieval pulled references or figure text instead of the best explanation.

Heading-based chunking worked best. It kept sections such as `3.2 Attention`, `3.2.1 Scaled Dot-Product Attention`, and related explanations together.

### Phase 1: Pipeline Restructure

Phase 1 focused on changing the project from a single prototype script into a cleaner modular RAG pipeline.

The goal was not to improve retrieval quality yet. The goal was to keep the same basic behavior while separating each responsibility into its own file.

#### What Changed

- Created a `rag/` Python package for reusable pipeline code.
- Added `rag/__init__.py` so Python can import the package.
- Moved hardcoded settings into `rag/config.py`.
- Moved logging setup and timing helper into `rag/logging_config.py`.
- Moved PDF reading, OCR, table extraction, formula detection, and visual detection into `rag/ingestion.py`.
- Moved heading-based chunking and chunk debug saving into `rag/chunking.py`.
- Moved embedding model setup, FAISS creation, and FAISS saving into `rag/vector_store.py`.
- Moved vector search logic into `rag/retrieval.py`.
- Moved LLM setup, token counting, prompt creation, and answer generation into `rag/generation.py`.
- Created `index_documents.py` as the indexing runner.
- Created `query_index.py` as the query runner.

#### New Project Flow

```text
index_documents.py
  -> read PDF
  -> extract text or OCR text
  -> chunk documents
  -> create FAISS vector store
  -> save FAISS index

query_index.py
  -> load existing FAISS index
  -> search similar chunks
  -> send retrieved context to LLM
  -> print answer
```

#### New Structure

```text
RAGS/
  index_documents.py
  query_index.py
  rag/
    __init__.py
    config.py
    logging_config.py
    ingestion.py
    chunking.py
    vector_store.py
    retrieval.py
    generation.py
```

#### Why This Matters

The old pipeline worked, but indexing, retrieval, generation, configuration, and logging were mixed together.

The new structure makes it easier to upgrade each part independently:

- ingestion can be improved without touching retrieval
- chunking can be tested separately
- FAISS indexing can be rebuilt only when needed
- querying can run without re-reading the PDF
- future API or UI layers can reuse the same modules

#### How To Run

Run from the project root:

```powershell
python .\index_documents.py
```

Then query the saved index:

```powershell
python .\query_index.py
```

### Phase 2: Better Document Ingestion

Phase 2 upgraded ingestion from a one-PDF prototype into a metadata-rich document ingestion layer.

#### What Changed

- Added support for loading multiple PDFs through `PDF_INPUT_PATHS`.
- Added file identity fields: `document_id`, `file_hash`, `file_name`, and `source`.
- Added page classification: `text_pdf`, `mixed_text_visual`, `scanned_or_visual_pdf`, and `low_text_pdf`.
- Kept OCR selective so PaddleOCR runs only when extracted text is below `OCR_MIN_TEXT_CHARS`.
- Added OCR metadata: `ocr_used`, `ocr_confidence`, `ocr_line_count`, and `ocr_text_chars`.
- Added table and visual metadata: `table_count`, `table_text`, `image_count`, `drawing_count`, and `visual_notes`.
- Preserved ingestion metadata through chunking and FAISS metadata.
- Updated chunk IDs to include `document_id`, avoiding collisions across multiple PDFs.

#### Why This Matters

The pipeline now knows where each chunk came from, how it was extracted, and what kind of page produced it. This is the foundation for source citations, filtering, debugging, incremental indexing, and better production observability.

### Phase 3: Text Cleaning

Phase 3 started the text-cleaning layer that runs after extraction and before chunking.

#### What Was Added

- Created `rag/text_cleaning.py`.
- Added whitespace normalization.
- Added page-number detection.
- Added OCR garbage-line detection.
- Added repeated header/footer detection.
- Added repeated paragraph deduplication.
- Added protected-block handling for tables and formulas.
- Connected ingestion to call `clean_document_pages(documents)` before returning extracted pages.

#### Fixes Completed

- Fixed `clean_document_pages()` so it returns cleaned page records.
- Fixed protected table/formula block detection.
- Preserved protected table and formula text during cleaning.
- Removed unsafe lowercase line merging that could join separate words.
- Improved whitespace normalization to collapse repeated spaces and tabs.
- Preserved valid short OCR words such as `is`, `to`, and `AI`.
- Improved repeated header/footer detection so one page does not double-count the same line.

### Phase 4: Advanced Chunking

Phase 4 moved chunking beyond simple heading-based character chunks.

The pipeline now creates parent sections for larger context and child chunks for retrieval. FAISS indexes the smaller child chunks, while each child chunk keeps a `parent_id` so later retrieval can expand back to the larger parent section.

#### What Changed

- Replaced the old mixed chunking implementation with one clean Phase 4 chunking flow.
- Added heading parsing for numbered headings such as `1 Introduction` and `1.1 Background`.
- Added heading hierarchy tracking with `section_path`.
- Added parent section creation.
- Added child chunk creation for retrieval.
- Added token-style chunk counting.
- Added adaptive overlap for long child chunks.
- Saved parent sections to `chunks_files/parent_sections.json`.
- Saved child chunks to `chunks_files/child_chunks.json`.
- Kept the existing debug chunk output path for inspection.
- Added parent-child metadata into FAISS metadata.

#### New Chunking Flow

```text
cleaned page records
  -> detect headings
  -> build parent sections
  -> preserve section_path hierarchy
  -> split parent sections into child chunks
  -> store child chunks in FAISS
  -> keep parent_id for future context expansion
```

#### Metadata Stored Per Child Chunk

- `chunk_id`
- `parent_id`
- `chunk_type`
- `document_id`
- `file_hash`
- `file_name`
- `source`
- `heading`
- `section_path`
- `page_start`
- `page_end`
- `extraction_method`
- `extraction_methods`
- `page_types`
- `table_count`
- `image_count`
- `drawing_count`
- `token_count`
- `parent_token_count`
- `text`

#### Verification

- Syntax check passed for chunking and vector-store code.
- Phase 4 chunking smoke test passed.
- Long-text token splitting smoke test passed.
- FAISS index was not rebuilt during verification.

### Phase 5: Better Embeddings

Phase 5 improved the embedding layer so retrieval experiments can compare models and avoid recomputing the same embeddings repeatedly.

#### What Changed

- Added embedding model candidates in `rag/config.py`.
- Added `rag/embeddings.py` with `CacheHuggingFaceEmbeddings`.
- Added SQLite-backed embedding cache at `embedding_cache/embeddings.sqlite3`.
- Added text hashing so identical text with the same model reuses the same vector.
- Added batched embedding creation with `EMBEDDING_BATCH_SIZE`.
- Kept normalized embeddings enabled through `NORMALIZE_EMBEDDINGS`.
- Updated `rag/vector_store.py` to use the cached embedding wrapper.
- Added `compare_embeddings.py` to compare embedding models with simple semantic queries.

#### Embedding Models Compared

```text
mini      -> sentence-transformers/all-MiniLM-L6-v2
bge-small -> BAAI/bge-small-en-v1.5
bge-base  -> BAAI/bge-base-en-v1.5
e5-base   -> intfloat/e5-base-v2
```

#### Comparison Results

We compared four embedding models using three simple semantic retrieval queries.

| Model | Optimizer | Attention | Positional Encoding | Average |
|---|---:|---:|---:|---:|
| `all-MiniLM-L6-v2` | 0.4668 | 0.4645 | 0.6345 | 0.5219 |
| `bge-small-en-v1.5` | 0.6783 | 0.7531 | 0.8388 | 0.7567 |
| `bge-base-en-v1.5` | 0.6633 | 0.7047 | 0.7754 | 0.7145 |
| `e5-base-v2` | 0.8357 | 0.8346 | 0.8958 | 0.8554 |

All four models selected the correct matching text for the test queries.

In this small sanity test, `e5-base-v2` produced the strongest similarity scores, followed by `bge-small-en-v1.5`.

This is not a final benchmark. Final model choice should be based on real project queries, real document chunks, retrieval accuracy, latency, memory usage, and index size.

#### Runtime Notes

- HuggingFace downloaded model files on the first run.
- The `HF_TOKEN` warning is not blocking, but setting `HF_TOKEN` can improve download limits.
- The Windows symlink warning is not blocking. HuggingFace caching still works, but may use more disk space.
- If `EMBEDDING_MODEL_NAME` changes, rebuild the FAISS index because vectors from different embedding models should not be mixed.

#### Next Embedding Improvement

For `e5-base-v2`, queries and passages should be formatted with prefixes:

```text
query: user question
passage: document chunk
```

That model family is usually trained to perform best with those prefixes.

### Phase 6: Production Vector Store

Phase 6 upgraded FAISS from an always-rebuild index into a smarter production-style vector store workflow.

The pipeline now saves metadata beside the FAISS index and can decide whether the existing index is still current.

#### What Changed

- Added `INDEX_VERSION` and `INDEX_METADATA_PATH` in `rag/config.py`.
- Added `rag/index_metadata.py` for index metadata and source manifests.
- Added source manifests using PDF path, file name, file hash, file size, and modified time.
- Added index metadata with pipeline version, embedding model, chunk count, vector count, and source list.
- Added FAISS existence checks for `index.faiss` and `index.pkl`.
- Added helper logic to load an existing FAISS index when it is current.
- Added helper logic to save FAISS with `index_metadata.json`.
- Updated indexing flow so unchanged documents can skip full rebuilds.

#### Generated Files

After the Phase 6 rebuild, these files were generated:

```text
faiss_index/index.faiss
faiss_index/index.pkl
faiss_index/index_metadata.json
chunks_files/parent_sections.json
chunks_files/child_chunks.json
chunks_files/heading_chunking.json
```

Current Phase 6/7 index metadata shape:

```text
pipeline_version: phase7-advanced-retrieval-v1
index_version: faiss-v1
embedding_model: sentence-transformers/all-MiniLM-L6-v2
sources: 1 PDF
chunk_count: 11
vector_count: 11
```

The current indexed source is:

```text
Leave-and-Holiday-Policy.pdf
```

If more PDFs are added to `folders/`, run `python .\index_documents.py` again so FAISS and BM25 are rebuilt for the new corpus.

#### Rebuild Logic

```text
same PDFs + same hashes + same embedding model + same pipeline version
  -> load existing FAISS index

changed PDF + changed embedding model + changed pipeline/index version
  -> rebuild FAISS index and save new metadata
```

#### Current Limitation

This is smart full-rebuild behavior, not true incremental indexing.

If one document changes, the current design rebuilds the FAISS index. True incremental indexing will come later with a vector database that supports upsert/delete workflows, such as Qdrant, Milvus, Weaviate, or Postgres `pgvector`.

### Phase 7: Advanced Retrieval

Phase 7 upgraded retrieval from simple vector similarity search into a hybrid retrieval flow.

The query path now combines dense FAISS retrieval with BM25 keyword retrieval, merges duplicate chunks, reranks results, and expands selected child chunks back to parent sections for richer final context.

#### What Changed

- Added advanced search orchestration in `rag/retrieval.py`.
- Added dense top-k retrieval through FAISS.
- Added BM25 keyword retrieval through `rag/keyword_retrieval.py`.
- Added hybrid result merging with dense and keyword score normalization.
- Added duplicate removal by `chunk_id`.
- Added lightweight lexical reranking after retrieval.
- Added parent-section context expansion using `rag/parent_context.py`.
- Added metadata filtering support through `rag/retrieval_filters.py`.
- Updated `query_index.py` to unwrap retrieved documents before answer generation.
- Updated `rag/generation.py` so it can accept either plain `Document` objects or retrieval result dictionaries.
- Updated `CacheHuggingFaceEmbeddings` to implement LangChain's `Embeddings` interface.
- Added `rank-bm25` to `requirements.txt`.
- Updated `PIPELINE_VERSION` to `phase7-advanced-retrieval-v1`.

#### New Retrieval Flow

```text
user query
  -> dense search in FAISS
  -> keyword search in BM25
  -> metadata filtering if filters are provided
  -> merge results by chunk_id
  -> normalize dense and keyword scores
  -> compute final hybrid score
  -> rerank with lexical overlap
  -> expand selected child chunks to parent sections
  -> pass final context to generation
```

#### Generated Files

After the Phase 7 rebuild, these files are available:

```text
faiss_index/index.faiss
faiss_index/index.pkl
faiss_index/index_metadata.json
faiss_index/bm25_index.json
chunks_files/parent_sections.json
chunks_files/child_chunks.json
chunks_files/heading_chunking.json
```

Current index metadata:

```text
pipeline_version: phase7-advanced-retrieval-v1
index_version: faiss-v1
embedding_model: sentence-transformers/all-MiniLM-L6-v2
sources: 1 PDF
chunk_count: 11
vector_count: 11
```

#### Validation

- Syntax check passed for 18 project Python files.
- Retrieval modules import successfully inside `.venv`.
- BM25 keyword search returns results from `faiss_index/bm25_index.json`.
- Parent sections load successfully from `chunks_files/parent_sections.json`.
- `advanced_search()` smoke test returned hybrid results with both `dense` and `keyword` retrieval types.
- Parent context expansion returned `context_type: parent_section`.

### Phase 8: Better Prompting And Answering

Phase 8 improved the answer-generation layer so the model receives cleaner, smaller, source-labeled context and is forced to answer only from retrieved evidence.

#### What Changed

- Added a stricter document QA prompt in `rag/generation.py`.
- Forced the model to answer only from retrieved context.
- Added the fallback response `Not found in document.` when context is insufficient.
- Added source IDs such as `[S1]`, `[S2]`, and `[S3]` into the context.
- Added source metadata in each context block: file name, page range, heading, section path, and chunk ID.
- Added context token budgeting through `MAX_CONTEXT_TOKENS`.
- Added source chunk limits through `MAX_SOURCE_CHUNKS` and `MAX_SOURCE_CHUNK_CHARS`.
- Added final `Sources Used` output after the model answer.
- Added final `Source Chunks` output so the exact evidence sent to the model is visible.
- Updated `query_index.py` to pass full retrieval result dictionaries into generation, preserving retrieval metadata.

#### New Answering Flow

```text
advanced retrieval results
  -> keep full retrieval metadata
  -> format top chunks as [S1], [S2], [S3]
  -> include source, pages, heading, section path, and chunk_id
  -> trim context to MAX_CONTEXT_TOKENS
  -> ask LLM with strict grounded-answer rules
  -> return Not found in document when context is too weak
  -> append Sources Used
  -> append Source Chunks
```

#### Phase 8 Config

```text
LLM_MAX_NEW_TOKENS = 300
MAX_CONTEXT_TOKENS = 1400
MAX_SOURCE_CHUNKS = 4
MAX_SOURCE_CHUNK_CHARS = 700
MIN_CONTEXT_CHARS = 120
ANSWER_NOT_FOUND_MESSAGE = Not found in document.
```

#### Example Source Block

```text
[S1]
Source: attentionallyouneed.pdf
Pages: 7-8
Heading: 5.3 Optimizer
Section: 5 Training > 5.3 Optimizer
Chunk ID: attentionallyouneed-...-child-1

Text:
...
```

#### Validation

- `py_compile` passed for `rag/generation.py`, `rag/config.py`, and `query_index.py`.
- Source formatting smoke test passed with a fake model loader.
- Source IDs and source chunk reporting were verified without running the full LLM.

### Phase 9: Evaluation, Testing, And Guardrails

Phase 9 added a repeatable evaluation layer so retrieval and answer quality can be checked after each pipeline change.

This phase was added after a real failure: the pipeline retrieved useful leave-policy context, but the LLM answered the wrong number. The fix added extractive numeric guardrails, source-aware context checks, and an evaluation command that catches this kind of regression.

#### What Changed

- Added `evaluation/eval_dataset.json` with regression questions and expected evidence.
- Added `rag/evaluation.py` for reusable evaluation checks.
- Added `evaluate_rag.py` as the root evaluation runner.
- Added config paths for `EVALUATION_DATASET_PATH` and `EVALUATION_REPORT_PATH`.
- Added retrieval checks for expected source files and expected context snippets.
- Added optional answer-generation checks through `--with-generation`.
- Added citation validation so cited `[S1]` style IDs must exist in `Sources Used`.
- Added skip handling when an evaluation case expects a source PDF that is not currently indexed.
- Improved generation guardrails for numeric entitlement questions.
- Added a plain relevance check so unrelated questions return `Not found in document.` instead of relying on the LLM.

#### Evaluation Commands

Fast retrieval-only evaluation:

```powershell
python .\evaluate_rag.py
```

Full retrieval plus generation evaluation:

```powershell
python .\evaluate_rag.py --with-generation
```

The report is saved to:

```text
evaluation/eval_report.json
```

#### Current Evaluation Result

The current index contains only:

```text
Leave-and-Holiday-Policy.pdf
```

The latest generation-enabled evaluation result:

```text
Cases: 5
Evaluated: 4
Skipped: 1
Retrieval: 4/4
Answers: 4/4
Citations: 4/4
```

The skipped case is `attention_optimizer` because `attentionallyouneed.pdf` is not currently in the indexed corpus.

### Phase 10: Runtime Hardening

Phase 10 reduced import-time side effects and made runtime behavior safer for production-style execution.

Before this phase, importing some modules immediately loaded heavy HuggingFace models or assumed a specific GPU device. That is acceptable for notebooks, but it is risky in APIs, workers, tests, and deployment environments.

#### What Changed

- Changed `CacheHuggingFaceEmbeddings` so the underlying HuggingFace embedding model loads lazily.
- Kept the SQLite embedding cache initialized early, but delayed the expensive model load until an actual embedding is missing or a query must be embedded.
- Changed `rag/generation.py` so TinyLlama loads only when the fallback LLM generation path is actually needed.
- Replaced LLM-tokenizer-based context counting with a lightweight local token estimate.
- Added `OCR_DEVICE` in `rag/config.py`.
- Made PaddleOCR use `OCR_DEVICE` instead of hardcoded `gpu:0`.
- Added environment-variable control through `RAG_OCR_DEVICE`.
- Verified that `rag.generation` and `rag.vector_store` can be imported without loading the LLM or embedding model.

#### Runtime Behavior

```text
import rag.generation
  -> no TinyLlama load

import rag.vector_store
  -> no HuggingFace embedding model load

query/evaluation with cached embeddings
  -> no embedding model load for cached query vectors

answer generation with extractive guardrails
  -> no TinyLlama load

answer generation requiring free-form LLM output
  -> TinyLlama loads lazily
```

#### Validation

- `py_compile` passed for runtime-touched files.
- `import rag.generation` passed without loading TinyLlama.
- `import rag.vector_store` passed without loading the HuggingFace embedding model.
- `python .\evaluate_rag.py` passed with retrieval `4/4`.
- `python .\evaluate_rag.py --with-generation` passed with retrieval `4/4`, answers `4/4`, and citations `4/4`.
- `python .\query_index.py` returned the correct leave entitlement answer.

### Phase 11: Service And API Layer

Phase 11 added an operational layer over the local RAG pipeline so querying is no longer tied only to a script.

#### What Changed

- Added `rag/query_service.py` as the shared query service for CLI and API usage.
- Added singleton FAISS loading so the vector store is loaded once per process.
- Added index readiness checks before query execution.
- Added index health output with FAISS, BM25, metadata, chunk count, vector count, and indexed source names.
- Added `rag/api.py` with a FastAPI app.
- Added `run_api.py` as the root API launcher.
- Added API host/port configuration with `RAG_API_HOST` and `RAG_API_PORT`.
- Updated `query_index.py` to call the shared query service instead of duplicating retrieval/generation wiring.
- Added `fastapi` and `uvicorn[standard]` to `requirements.txt`.

#### API Endpoints

```text
GET  /health    -> index readiness and indexed sources
GET  /metadata  -> saved FAISS/index metadata
POST /query     -> answer a user query
POST /reload    -> reload the FAISS index in the running process
```

Example query body:

```json
{
  "query": "How many casual leaves are available?",
  "filters": null,
  "top_k": 4,
  "include_sources": true
}
```

#### How To Run The API

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Start the API:

```powershell
python .\run_api.py
```

Default local URL:

```text
http://127.0.0.1:8000
```

Optional runtime configuration:

```powershell
$env:RAG_API_HOST="127.0.0.1"
$env:RAG_API_PORT="8000"
```

#### Validation

- Syntax check passed for the new API and service files.
- `/health` returned status `ok`.
- `/health` reported the current indexed source: `Leave-and-Holiday-Policy.pdf`.
- `/query` returned the same grounded answer as `query_index.py`.
- `python .\query_index.py` passed after switching to the shared query service.
- `python .\evaluate_rag.py --with-generation` passed with retrieval `4/4`, answers `4/4`, and citations `4/4`.

### Phase 12: Diagnostics And Index Audit

Phase 12 added an operational diagnostics command to catch corpus/index mismatches before they become wrong answers.

This phase was added because the pipeline can only answer from documents that are actually indexed. If a PDF is visible in the IDE but not present in the FAISS/BM25 index, retrieval will not use it.

#### What Changed

- Added `rag/diagnostics.py`.
- Added `diagnose_rag.py` as a root diagnostics runner.
- Added checks for FAISS readiness.
- Added checks for BM25 readiness.
- Added checks for index metadata readiness.
- Added checks for stale index config, including index version, pipeline version, and embedding model.
- Added PDF corpus comparison between configured input paths and saved index metadata.
- Added file-hash comparison to detect PDFs changed after indexing.
- Added detection for PDFs on disk but not indexed.
- Added detection for indexed PDFs missing from disk.
- Added evaluation-report summary in the diagnostics output.
- Added JSON diagnostics output for automation.
- Added `--fail-on-warning` for CI-style usage.

#### Diagnostics Command

Human-readable report:

```powershell
python .\diagnose_rag.py
```

JSON report:

```powershell
python .\diagnose_rag.py --json
```

CI-style gate:

```powershell
python .\diagnose_rag.py --fail-on-warning
```

#### Current Diagnostics Result

The current index files are ready:

```text
FAISS ready: yes
BM25 ready: yes
metadata ready: yes
config current: yes
sources current: yes
```

The current indexed corpus is:

```text
Leave-and-Holiday-Policy.pdf
```

The diagnostics status is currently:

```text
warning
```

Reason:

```text
attention_optimizer evaluation case expects attentionallyouneed.pdf,
but that PDF is not currently indexed.
```

To clear this warning, either add the expected PDF to `folders/` and rebuild the index, or remove/update the evaluation case if that document is no longer part of the target corpus.

### Phase 13: Runtime Configuration And Operational Checks

Phase 13 added production-oriented runtime controls and request tracing.

#### What Changed

- Added explicit `.env` loading through `python-dotenv`.
- Added `.env.example` with common runtime settings.
- Added typed environment parsing for integers and booleans.
- Added safe validation for `RAG_API_PORT`, OCR settings, retrieval top-k values, and retrieval feature flags.
- Added configurable logging settings:
  - `RAG_LOG_LEVEL`
  - `RAG_LOG_FORMAT`
  - `RAG_LOG_FILE`
- Added request ID support for API calls.
- Added API middleware that accepts or creates `X-Request-ID`.
- Added the request ID to every log record.
- Added request completion logs with method, path, status code, and duration.
- Added `check_rag.py` as a consolidated local/CI validation command.

#### Environment Settings

Start from:

```text
.env.example
```

Common settings:

```text
RAG_API_HOST=127.0.0.1
RAG_API_PORT=8000
RAG_LOG_LEVEL=INFO
RAG_LOG_FORMAT=text
RAG_LOG_FILE=rag_pipeline.log
RAG_REQUEST_ID_HEADER=X-Request-ID
RAG_OCR_DEVICE=cpu
```

For JSON logs:

```text
RAG_LOG_FORMAT=json
```

#### Request Tracing

API clients can pass:

```text
X-Request-ID: some-client-request-id
```

The API returns the same header in the response and includes it in logs.

#### Production Check Command

Run syntax checks, diagnostics, and evaluation:

```powershell
python .\check_rag.py
```

Include answer generation checks:

```powershell
python .\check_rag.py --with-generation
```

Fail when diagnostics status is warning or not ready:

```powershell
python .\check_rag.py --fail-on-warning
```

Current full check:

```text
Python syntax: pass
Diagnostics: warning
Evaluation: pass
```

The diagnostics warning is expected until the skipped evaluation case is aligned with the indexed corpus.

### Phase 14: Index Artifact Integrity And Offline Runtime Safety

Phase 14 hardened local FAISS artifact loading and model-loading behavior.

FAISS uses a pickle file for part of its local index state. Pickle deserialization is unsafe if the artifact is untrusted or tampered with, so the pipeline now records hashes for the index artifacts and verifies them before loading the vector store.

#### What Changed

- Added `rag/artifact_integrity.py`.
- Added `seal_index.py`.
- Added `INDEX_ARTIFACT_MANIFEST_PATH`.
- Added `INDEX_ARTIFACT_MANIFEST_VERSION`.
- Added `RAG_VERIFY_INDEX_ARTIFACTS`.
- Added SHA-256 hashing for:
  - `faiss_index/index.faiss`
  - `faiss_index/index.pkl`
  - `faiss_index/bm25_index.json`
  - `faiss_index/index_metadata.json`
- Updated FAISS save flow so new indexes write `artifact_manifest.json`.
- Updated FAISS load flow so index artifacts are verified before `FAISS.load_local(...)`.
- Updated diagnostics and `/health` to report artifact manifest readiness and verification status.
- Added per-page OCR failure handling so one OCR failure does not crash the full ingestion job.
- Added `ocr_error_count` metadata to child chunks and API source summaries.
- Added `RAG_HF_LOCAL_FILES_ONLY` so HuggingFace model loading can run from local cached artifacts without internet access.

#### Seal Existing Index Artifacts

For an existing trusted local index, create a manifest with:

```powershell
python .\seal_index.py
```

Current sealed files:

```text
faiss_index/index.faiss
faiss_index/index.pkl
faiss_index/bm25_index.json
faiss_index/index_metadata.json
```

#### Artifact Verification

Artifact verification is enabled by default:

```text
RAG_VERIFY_INDEX_ARTIFACTS=true
```

If a required artifact is missing or its hash changes, loading the vector store fails with an explicit error and the index should be rebuilt:

```powershell
python .\index_documents.py
```

#### Offline Model Loading

HuggingFace local-only mode is enabled by default:

```text
RAG_HF_LOCAL_FILES_ONLY=true
```

This prevents production query paths from unexpectedly calling the internet. For first-time model downloads on a development machine, temporarily set:

```text
RAG_HF_LOCAL_FILES_ONLY=false
```

Then switch it back to `true` once model files are cached.

#### Current Operational Status

The current sealed index is valid and queryable:

```text
artifact manifest ready: yes
artifacts verified: yes
```

The configured `folders/` directory currently contains 3 PDFs, but the sealed index contains 1 PDF:

```text
Indexed:
- Leave-and-Holiday-Policy.pdf

Not yet indexed:
- 04-Policy-Manual-Apr-2016-excl-SAICA.pdf
- Company-Policy-and-Procedure-June-1.18-V6.0.pdf
```

That means questions about dress code or other policies from the two unindexed PDFs will correctly return `Not found in document.` until the index is rebuilt successfully.

Current full validation:

```text
direct service query: pass
check_rag.py --with-generation: pass
diagnostics: warning
```

The diagnostics warning is expected because the folder corpus and index metadata are intentionally out of sync right now.

### Phase 15: Corpus Preflight And OCR Budgeting

Phase 15 added a preflight step so large or OCR-heavy PDF corpora can be inspected before running a full rebuild.

This was added after the folder corpus grew from 1 PDF to 3 PDFs and a blind rebuild became expensive. The goal is to estimate indexing cost without loading PaddleOCR or embedding models.

#### What Changed

- Added `rag/preflight.py`.
- Added `preflight_corpus.py`.
- Added no-OCR PDF analysis for configured input paths.
- Added page count, text-page count, visual-page count, OCR-candidate count, and average text density.
- Added OCR budget settings:
  - `RAG_ENABLE_OCR`
  - `RAG_OCR_MAX_PAGES_PER_DOCUMENT`
- Added ingestion safeguards so OCR-heavy PDFs do not run unbounded OCR.
- Added page-level metadata:
  - `ocr_needed`
  - `ocr_attempted`
  - `ocr_skipped_reason`
- Added chunk/source metadata:
  - `ocr_error_count`
  - `ocr_skipped_count`
- Added preflight summary into `diagnose_rag.py`.

#### Preflight Command

Human-readable report:

```powershell
python .\preflight_corpus.py
```

JSON report:

```powershell
python .\preflight_corpus.py --json
```

Page-level JSON report:

```powershell
python .\preflight_corpus.py --json --include-pages
```

#### Current Preflight Result

The current configured corpus in `folders/`:

```text
PDFs: 3
Pages: 157
OCR candidate pages: 12
OCR page budget per document: 25
OCR pages skipped by budget: 0
```

Per document:

```text
04-Policy-Manual-Apr-2016-excl-SAICA.pdf
  pages: 43
  OCR candidates: 0

Company-Policy-and-Procedure-June-1.18-V6.0.pdf
  pages: 109
  OCR candidates: 12

Leave-and-Holiday-Policy.pdf
  pages: 5
  OCR candidates: 0
```

#### Current Index Status

The preflight sees all 3 PDFs, but the sealed FAISS index still contains only:

```text
Leave-and-Holiday-Policy.pdf
```

So questions about policies in the other two PDFs, such as dress code, will return:

```text
Not found in document.
```

until `python .\index_documents.py` completes successfully for the full corpus.

### Conclusion

So far, the project has completed the main production RAG foundations:

1. Reading multiple PDFs, including scanned PDFs through PaddleOCR.
2. Cleaning extracted text before chunking.
3. Creating parent-child chunks with rich metadata.
4. Caching and comparing embedding models.
5. Saving production-style FAISS index metadata.
6. Running hybrid retrieval with dense search, BM25 search, reranking, filtering support, and parent-context expansion.
7. Generating grounded answers with source IDs, page-aware citations, context limits, and visible evidence chunks.
8. Evaluating retrieval, generation, citations, not-found behavior, and indexed-source coverage with repeatable regression tests.
9. Hardening runtime behavior with lazy model loading and configurable OCR device selection.
10. Exposing the query path through a reusable service layer and FastAPI application.
11. Auditing corpus/index/evaluation health with a diagnostics command.
12. Adding environment-based runtime config, request IDs, structured logging support, and a production check command.
13. Verifying local index artifacts before FAISS deserialization and supporting offline model loading.
14. Preflighting the PDF corpus and enforcing OCR budgets before expensive rebuilds.

For structured documents such as research papers, manuals, and technical PDFs, heading-based chunking is usually better than blindly splitting by fixed size.

The biggest learning is:

```text
RAG quality depends heavily on chunk quality.
```

Embeddings and FAISS can only retrieve what the chunks represent. If chunks are broken, noisy, or too small, retrieval quality becomes weak.

### Next Improvements

- Add a stronger cross-encoder reranker for final top-k results.
- Add true incremental indexing with document-level upsert/delete support.
- Add a production API/service layer over indexing and querying.
- Add request validation, health checks, lifecycle startup/shutdown, and structured runtime configuration.
