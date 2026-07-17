# RAG Grounding and Source-Metadata Troubleshooting

This document records the RAG failures diagnosed on July 17, 2026, their root
causes, the implemented fixes, verification results, and known limitations.

For the consolidated current architecture and operating instructions, see
[RAG Implementation Guide](RAG_IMPLEMENTATION_GUIDE.md).

## System Areas Changed

- `rag/generation.py`: grounding, extraction, citation filtering
- `rag/chunking.py`: page-aware child chunks
- `rag/config.py`: page-aware pipeline version
- `query_index.py`: readable terminal output and UTF-8 handling
- `tests/test_generation_grounding.py`: answer-grounding regressions
- `tests/test_chunking_pages.py`: page-metadata regression
- FAISS and BM25 artifacts: rebuilt after the metadata change

## 1. Unsupported Kidney-Stone Answer

### Symptom

For this query:

```text
What are the symptoms of kidney stones?
```

the model returned nausea, vomiting, mental-status changes, edema,
hypertension, oliguria, a pericardial friction rub, and asterixis.

### Root cause

Those facts appeared in retrieved text, but the passage described acute kidney
injury and uremia rather than kidney stones. The old grounding gate counted
generic lexical overlap and could combine relevant-looking words across
different sources. It established topical similarity, not factual support.

The initial test query was also truncated as `kidney st`, which weakened
retrieval.

### Fix

The grounding gate now:

1. Separates subject terms from intent terms such as `symptom`, `sign`,
   `cause`, `diagnosis`, and `treatment`.
2. Requires the complete subject to occur in one source.
3. Requires subject terms to occur within a short token window.
4. Rejects terms split across unrelated sources or distant parts of one large
   mixed-topic chunk.
5. Uses a conservative kidney-stone symptom extractor only when the same
   source contains stone/calculus terminology and the documented symptom
   statement, including `colicky pain` and `hematuria`.

The extractive path uses only document text and retains its source citation.

## 2. Valid Evidence Returned "Not Found"

### Symptom

For this query:

```text
What to do if you have Vitamin B12 deficiency?
```

the retrieved text contained Vitamin B12 treatment instructions, but the
system returned `Not found in document.`

### Root cause

The stricter grounding gate incorrectly treated conversational words such as
`you` and `have` as part of the subject. It required those words to appear near
`vitamin`, `b12`, and `deficiency`, even though medical source text normally
does not repeat the user's conversational phrasing.

### Fix

Question-framing words including `you`, `your`, `have`, `has`, and `if` were
added to the stopword set. The effective subject is now:

```text
vitamin + b12 + deficiency
```

The live context passed the corrected gate (`LIVE_GATE True`).

## 3. Unrelated Sources Listed as "Sources Used"

### Symptom

The answer cited one source, but every retrieved candidate appeared under
`Sources Used` and `Source Chunks`. This made unrelated retrieval results look
like evidence for the answer.

### Root cause

`build_final_answer()` formatted the full list of selected retrieval sources.
It did not compare them with source IDs cited in the answer.

### Fix

`get_cited_sources()` extracts citations such as `[S1]` and `[S2]` from the
answer. `build_final_answer()` now includes only those cited records under:

- `Sources Used`
- `Source Chunks`

Retrieved but uncited candidates are no longer presented as supporting
evidence.

## 4. Incorrect or Excessively Broad Page Numbers

### Symptom

A short answer passage could be displayed with a range such as `363-411`, even
when the relevant text occurred on only one or two pages.

### Root cause

The old chunker combined a complete parent section across many pages and then
split the combined string into child chunks. Every child inherited the
parent's full `page_start` and `page_end`, so child metadata did not identify
the pages containing that child's words.

### Fix

Page-aware chunking was added:

1. Every parent section retains `text_segments`, each containing its original
   page number and text.
2. Token splitting carries the page number alongside every word.
3. Each child calculates its own `page_start` and `page_end` from the words it
   actually contains.
4. Overlap crossing a page boundary correctly produces a two-page range.
5. A chunk containing words from only one page reports only that page.

The pipeline version was changed to:

```text
phase7-advanced-retrieval-v2-page-aware
```

This forced regeneration of the chunk files and search indexes. The rebuild
completed successfully with 1,337 child chunks.

Example page-aware results for the depression query included focused ranges
such as `296-297`, `305-306`, and `278-279` instead of a whole-section range.

## 5. Terminal Logs and Answer Were Difficult to Separate

### Symptom

FAISS, embedding, model-loading, and generation logs appeared immediately
beside the final answer, making it difficult to identify where the result
started and ended.

### Fix

`query_index.py` now prints a clearly delimited report:

```text
========================================================================================
RAG QUERY RESULT
========================================================================================
QUERY: <question>
RETRIEVED CHUNKS: <count>
----------------------------------------------------------------------------------------
ANSWER AND EVIDENCE
----------------------------------------------------------------------------------------
<answer, cited sources, and cited evidence>
========================================================================================
END OF RAG QUERY RESULT
========================================================================================
```

It also:

- configures UTF-8 output with replacement for unsupported characters;
- flushes output to reduce interleaving with logs; and
- uses a `main()` guard so importing the module does not execute a query.

## Validation

Run the complete test suite with:

```powershell
python -m unittest discover -s tests -v
```

Seven regression tests passed after the final changes. They verify that:

- unrelated sources cannot jointly satisfy a query subject;
- distant terms in a large source do not pass the grounding gate;
- genuinely relevant subject terms are accepted;
- conversational query wording does not cause false rejection;
- kidney-stone symptoms are extracted only from supporting text;
- only cited sources appear in the final evidence output; and
- child chunks report pages containing their own words.

Python compilation checks also passed for the changed runtime files.

## Index Rebuild Requirement

Changes to chunk text or metadata do not repair an existing FAISS/BM25 index.
After a chunking or metadata change, run:

```powershell
python .\index_documents.py
```

The pipeline version should also be bumped so stale artifacts are detected.

## Known Limitations

### Heading false positives

The current heading parser can interpret a table row such as
`0 Closed More than 4 Firm posterior -3` as a section heading. Page and file
metadata are now page-aware, but the displayed section name can still be
incorrect. A future change should strengthen heading detection using layout,
font, repetition, and table-row checks.

### OCR permission errors

During the rebuild, PaddleOCR could not read this cached model file because of
a filesystem permission error:

```text
C:\Users\karun\.paddlex\official_models\PP-LCNet_x1_0_textline_ori\inference.yml
```

Indexing continued with available embedded PDF text and completed. Pages that
depend entirely on OCR may still have missing or degraded text until the model
directory permission is corrected.

### PDF page number versus printed page label

The stored page number is the PDF's physical page position. If a book's printed
page label differs because of cover pages, Roman-numeral front matter, or scan
offsets, the reported physical page can differ from the number printed on the
page. Supporting printed labels requires extracting or configuring a per-file
page offset/page-label map.

## Diagnostic Checklist

When an answer or citation looks wrong:

1. Confirm that the query is complete and correctly spelled.
2. Check whether the answer cites a source ID.
3. Confirm that `Sources Used` contains only IDs cited in the answer.
4. Verify that the cited chunk directly supports the claim, not just the topic.
5. Inspect `get_query_subject_terms(query)` for intent or conversational words.
6. Check whether required subject terms occur locally in one source.
7. Inspect the child's `file_name`, `page_start`, and `page_end` metadata.
8. Confirm the index uses the current pipeline version.
9. Rebuild the index after any chunking or metadata change.
10. Add a regression test before relaxing a grounding rule.

## Design Guidance

A retrieval similarity score is not proof that a passage supports an answer.
Grounding should validate the exact subject and evidence locally. Deterministic
extraction is appropriate only for narrow, high-confidence patterns. Broader
coverage should eventually add a dedicated reranker or entailment check between
the question, proposed answer, and every cited passage.

## Retrieval and Answer-Quality Improvements

The following general-purpose improvements were added after the original fixes:

- Domain-neutral query rewriting removes politeness and generic question
  framing without adding medical vocabulary by default.
- Optional domain expansions are available for `medical`, `hr`, and
  `technical` corpora through `RAG_QUERY_REWRITE_DOMAIN`.
- Retrieval searches with both the original and rewritten query, then
  deduplicates candidates. This preserves intent if a rewrite is imperfect.
- A local `cross-encoder/ms-marco-MiniLM-L-6-v2` model reranks the combined
  dense and BM25 candidates. If it cannot load, retrieval safely falls back to
  lexical reranking.
- The answer prompt uses an explicit direct-answer/supporting-details format
  and prohibits transferring facts between related subjects.
- Generated answers must cite at least one available source ID. Missing or
  invented citations cause the answer to be rejected as not found.
- Cross-encoder scores are exposed in query-service source diagnostics.

The downloaded reranker is stored in the ignored local path:

```text
models/ms-marco-MiniLM-L-6-v2
```

These changes do not alter indexed embeddings or chunk text, so they do not
require another FAISS/BM25 rebuild.

### Citation-format false rejection

The local 3B model did not always follow the exact `[S1]` citation syntax. The
answer contained valid document content, but strict post-generation validation
replaced it with `Not found in document.` Common source formats are now
normalized before validation, while missing and unknown source IDs remain
rejected.

### Repeated answer blocks

The same model can repeat a complete response until reaching the generation
limit. Output cleanup now detects a repeated opening line and retains the first
complete cited block.
