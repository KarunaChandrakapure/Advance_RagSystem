# RAG Implementation Guide

This guide describes the current production flow, all quality and grounding
improvements, configuration, local model setup, validation, operational tasks,
and known limitations as of July 17, 2026.

## Objectives

The system is designed to:

- answer only from indexed PDF evidence;
- retrieve both semantically and lexically relevant passages;
- handle conversational queries without becoming domain-specific;
- distinguish topical similarity from direct factual support;
- cite only sources used by the answer;
- report page-aware source metadata; and
- fail safely when a model or supporting passage is unavailable.

## End-to-End Flow

```text
PDF files
  -> embedded-text extraction
  -> OCR fallback for low-text pages
  -> heading-based parent sections
  -> page-aware child chunks
  -> MiniLM embeddings + FAISS
  -> BM25 keyword index

User query
  -> retain original query
  -> create domain-neutral rewritten query
  -> optional domain-term expansion
  -> FAISS search for original + rewritten query
  -> BM25 search for original + rewritten query
  -> merge and deduplicate candidates
  -> cross-encoder reranking
  -> lexical reranking fallback if unavailable
  -> select top candidates
  -> expand with parent context
  -> grounding gate
  -> deterministic extraction where appropriate
  -> grounded LLM generation otherwise
  -> citation validation
  -> cited-source filtering
  -> formatted terminal/API result
```

## Main Files

| File | Responsibility |
| --- | --- |
| `rag/config.py` | Environment-driven runtime configuration |
| `rag/ingestion.py` | PDF text, layout, and OCR ingestion |
| `rag/chunking.py` | Parent sections and page-aware child chunks |
| `rag/vector_store.py` | FAISS construction, persistence, and loading |
| `rag/keyword_retrieval.py` | BM25 indexing and search |
| `rag/query_rewriting.py` | Neutral rewriting and optional domain expansion |
| `rag/reranking.py` | Cross-encoder loading, scoring, and safe fallback |
| `rag/retrieval.py` | Dual-query hybrid retrieval and parent expansion |
| `rag/generation.py` | Context selection, grounding, extraction, prompting, citations |
| `rag/query_service.py` | Shared query API and source diagnostics |
| `query_index.py` | Command-line query entry point and formatted output |
| `index_documents.py` | Full index build/rebuild command |
| `check_rag.py` | Production health and evaluation checks |

## Configuration

The main settings are listed in `.env.example`.

### Retrieval

```env
RAG_DENSE_TOP_K=8
RAG_KEYWORD_TOP_K=8
RAG_FINAL_TOP_K=4
RAG_ENABLE_HYBRID_RETRIEVAL=true
RAG_ENABLE_RERANKING=true
RAG_ENABLE_PARENT_CONTEXT=true
```

- `DENSE_TOP_K` controls FAISS candidates per query variant.
- `KEYWORD_TOP_K` controls BM25 candidates per query variant.
- `FINAL_TOP_K` controls passages retained after reranking.
- Parent expansion supplies broader context while the retrieved child retains
  its source metadata.

### Query rewriting

```env
RAG_ENABLE_QUERY_REWRITE=true
RAG_QUERY_REWRITE_DOMAIN=
```

An empty domain keeps rewriting general-purpose. Supported optional values are:

```text
medical
hr
technical
```

Domain selection adds retrieval synonyms only. The original query is always
used for answer generation and cross-encoder intent scoring.

### Cross-encoder reranker

```env
RAG_ENABLE_CROSS_ENCODER_RERANKING=true
RAG_RERANKER_MODEL_NAME=models/ms-marco-MiniLM-L-6-v2
RAG_RERANKER_LOCAL_FILES_ONLY=true
RAG_RERANKER_BATCH_SIZE=16
```

The local reranker directory is ignored by Git because model weights are large.
If loading fails, the exception is logged once and the system uses the existing
lexical/hybrid reranker instead of failing the query.

### Offline model behavior

```env
RAG_HF_LOCAL_FILES_ONLY=true
```

Production defaults to local model loading. Set this to `false` only when an
intentional model download is required and network access is allowed.

## Local Reranker Installation

Download the configured model into the workspace:

```powershell
$env:HF_HUB_OFFLINE='0'
$env:TRANSFORMERS_OFFLINE='0'
python -c "from huggingface_hub import snapshot_download; snapshot_download('cross-encoder/ms-marco-MiniLM-L-6-v2', local_dir='models/ms-marco-MiniLM-L-6-v2')"
```

Using `local_dir` avoids Windows Hugging Face cache-symlink failures when
Developer Mode or symlink privileges are unavailable.

Successful live logs should contain:

```text
Loading cross-encoder reranker: models/ms-marco-MiniLM-L-6-v2
Started:Cross-encoder reranking
Finished:Cross-encoder reranking
```

The source diagnostics will then contain a numeric `cross_encoder_score`.

## Domain-Neutral Query Rewriting

`rewrite_query()` performs conservative normalization:

- normalizes whitespace and case;
- removes polite framing such as `can you tell me about`;
- removes generic framing such as `what to do if you have`;
- removes selected question prefixes; and
- strips trailing question punctuation.

It does not add medical terms unless `domain="medical"` is explicitly chosen.

Examples:

```text
Can you tell me about the joining procedure?
-> the joining procedure

What to do if you have Vitamin B12 deficiency?
-> vitamin b12 deficiency

What are the symptoms of depression? (no domain)
-> the symptoms of depression

What are the symptoms of depression? (medical domain)
-> the symptoms of depression signs clinical features
```

## Dual-Query Hybrid Retrieval

`advanced_search()` searches using both:

1. the exact original query; and
2. the rewritten retrieval query.

Both variants are sent to FAISS and BM25. Results are merged by `chunk_id`, and
the best dense and keyword scores are retained. Searching both variants avoids
depending completely on a potentially imperfect rewrite.

The merged candidate pool is kept larger than the final result set so the
cross-encoder has enough alternatives to rerank.

## Cross-Encoder Reranking

The embedding model scores the query and passage independently. A cross-encoder
instead reads the query and passage together, making it better at distinguishing
directly relevant evidence from passages that only share the topic.

The current model is:

```text
cross-encoder/ms-marco-MiniLM-L-6-v2
```

Raw scores are ranking values and do not need to be probabilities. Higher
scores are better within the same candidate set; negative scores are valid.

## Grounding Gate

Before free-form generation, `has_sufficient_context()` checks that the context
contains the actual query subject.

The gate:

- removes common stopwords and conversational framing;
- separates intent words from subject words;
- requires subject terms within one source;
- requires multi-term subjects within a short token window; and
- prevents unrelated passages from jointly satisfying the query.

Example rejected combination:

```text
Source A: acute kidney injury symptoms
Source B: renal stones causing obstruction
Query: symptoms of kidney stones
```

The words are topically related but do not form supporting evidence.

## Deterministic Extraction

Narrow extractors run before the LLM for cases where exact document values are
safer and more reliable:

- numeric entitlements;
- dress-code policies; and
- kidney-stone symptoms with explicit local evidence.

An extractor must require both the requested subject and the supporting fact in
the same source. New extractors should include regression tests and must not use
outside knowledge.

## Grounded Generation Prompt

The prompt requires:

- document-only answers;
- no transfer of facts between related subjects;
- citations for every factual statement;
- no invented sources, pages, quantities, diagnoses, symptoms, or treatments;
- exact-number preservation; and
- `Not found in document.` when direct support is absent.

The requested structure is:

```text
Direct Answer:
<concise cited answer>

Supporting Details:
- <supported cited detail>
```

## Citation Validation and Source Filtering

After generation, `validate_answer_citations()` requires:

- at least one citation for a non-not-found answer; and
- every cited ID to exist in the supplied context.

Missing or unknown citations cause the generated answer to be rejected as
`Not found in document.`

`get_cited_sources()` then filters the evidence output. Only source IDs actually
cited by the answer appear under `Sources Used` and `Source Chunks`. Retrieved
but uncited candidates are not presented as supporting evidence.

Citation-ID validation confirms source existence, not semantic entailment. A
future claim-level verifier can check whether every cited passage truly supports
its sentence.

Common model citation variants such as `[Source 1]`, `(S1)`, and `[1]` are
normalized to `[S1]` before validation. This preserves strict source-ID checks
without falsely rejecting an otherwise grounded answer because of formatting.

Small-model output cleanup also removes repeated complete answer blocks when
the model repeats its opening line while generating toward the token limit.

## Page-Aware Source Metadata

Parent sections retain page-tagged text segments. During token splitting, every
word retains its originating physical PDF page. Each child chunk calculates its
own `page_start` and `page_end` from the words it contains.

Consequences:

- single-page child chunks report one page;
- overlap crossing a boundary reports the correct two-page range; and
- children no longer inherit a broad whole-section range such as `363-411`.

Any change to chunk text, page metadata, or embeddings requires an index rebuild.

## Terminal Output

`query_index.py` separates runtime logs from the result with a visible report:

```text
RAG QUERY RESULT
QUERY: ...
RETRIEVED CHUNKS: ...
ANSWER AND EVIDENCE
...
END OF RAG QUERY RESULT
```

The CLI configures UTF-8 output, flushes its report, and uses a `main()` guard.

Run it with:

```powershell
python .\query_index.py
```

## Index Operations

Build or rebuild indexes:

```powershell
python .\index_documents.py
```

The current pipeline version is:

```text
phase7-advanced-retrieval-v2-page-aware
```

The version must change when an indexing behavior changes, ensuring stale
artifacts are detected.

The latest rebuild produced:

```text
1,337 child chunks
1,337 FAISS vectors
2 indexed PDFs
```

Query rewriting, reranking, prompting, and answer validation do not change index
content, so those changes alone do not require rebuilding FAISS/BM25.

## Testing and Verification

Run unit tests:

```powershell
python -m unittest discover -s tests -v
```

Run the production check:

```powershell
python .\check_rag.py
```

Run evaluation with generation when needed:

```powershell
python .\evaluate_rag.py --with-generation
```

The current suite contains 15 passing tests covering:

- page-aware child metadata;
- known, missing, and unknown citations;
- cited-source filtering;
- grounding across sources and local token windows;
- conversational subject matching;
- conservative symptom extraction;
- polite and generic query framing;
- opt-in domain expansion; and
- empty and unknown-domain rewrite behavior.

The latest production check passed syntax, artifact integrity, index currency,
source currency, retrieval, answer, citation, and not-found checks.

## Evaluation Dataset Warning

Some evaluation cases currently reference PDFs that are not indexed:

```text
Leave-and-Holiday-Policy.pdf
attentionallyouneed.pdf
```

These cases are skipped, not failed. Either add and index those PDFs or update
the evaluation dataset so its expected sources match the active corpus.

## Known Limitations

### Heading false positives

Table rows can still be misclassified as headings, producing labels such as:

```text
0 Closed More than 4 Firm posterior -3
```

This affects the displayed section label, not the corrected file/page metadata.

### OCR permissions

PaddleOCR encountered permission errors reading:

```text
C:\Users\karun\.paddlex\official_models\PP-LCNet_x1_0_textline_ori\inference.yml
```

Indexing continued with embedded text. OCR-only pages may remain incomplete
until the cached-model permissions are corrected.

### Physical versus printed pages

Reported pages are physical PDF positions. Printed book labels can differ due
to covers, front matter, Roman numerals, or scan offsets. Printed-label support
requires a PDF page-label map or a configured per-document offset.

### Citation entailment

The system verifies citation IDs but does not yet prove each claim is entailed
by its cited passage. This is the next major grounding improvement.

### Model deployment

The reranker directory is intentionally ignored by Git. Every deployment must
download or provision it separately. If absent, queries remain functional but
use the lower-quality fallback reranker.

## Recommended Next Improvements

1. Add claim-level citation entailment verification.
2. Strengthen heading detection with layout and table awareness.
3. Add corpus-specific evaluation questions for all indexed PDFs.
4. Track printed PDF page labels in addition to physical pages.
5. Compare `all-MiniLM-L6-v2` with BGE or E5 embeddings using the same dataset.
6. Add a debug flag that exposes retrieved-but-uncited candidates separately.
7. Evaluate a larger instruction model after retrieval quality is stable.

## Troubleshooting

For the chronological issue history, root causes, fixes, and diagnostic
checklist, see [RAG Grounding Troubleshooting](RAG_GROUNDING_TROUBLESHOOTING.md).
