# RAG Grounding Troubleshooting

This document records two answer-grounding failures found on July 17, 2026,
their causes, and the changes made to prevent regressions.

## 1. Unsupported Kidney-Stone Answer

### Observed behavior

The query was:

```text
What are the symptoms of kidney stones?
```

The generated answer listed nausea, vomiting, mental-status changes, edema,
hypertension, oliguria, a pericardial friction rub, and asterixis. Although
these statements occurred in retrieved chunks, the chunks described acute
kidney injury and uremia rather than kidney stones.

### Cause

`has_sufficient_context()` counted lexical overlap across broad, mixed-topic
sources. Generic words such as `kidney` and `symptoms` were enough to allow LLM
generation. The model then relabeled symptoms of another renal condition as
kidney-stone symptoms.

The original test query was also incomplete (`kidney st`), which reduced
retrieval quality.

### Solution

The grounding logic in `rag/generation.py` was changed to:

1. Separate subject terms from question-intent terms. Words such as `symptom`,
   `sign`, `cause`, `diagnosis`, and `treatment` no longer identify the subject.
2. Require all subject terms to occur in one source instead of combining terms
   found in unrelated sources.
3. Require the subject terms to occur within a short token window, preventing a
   long mixed-topic chunk from passing because its terms occur far apart.
4. Add a conservative extractive path for kidney-stone symptoms. It runs only
   when the same source contains stone/calculus terminology and the documented
   symptom statement (`colicky pain` and `hematuria`).
5. Use the complete query `What are the symptoms of kidney stones?` when testing.

The extractive answer preserves the source ID and page citation and does not use
the model's outside medical knowledge.

## 2. Evidence Present but Answer Returned “Not Found”

### Observed behavior

For this query:

```text
What to do if you have Vitamin B12 deficiency?
```

the retrieved chunk contained Vitamin B12 treatment instructions, but the
system returned:

```text
Not found in document.
```

### Cause

The tightened grounding gate interpreted conversational query words such as
`you` and `have` as subject terms. It therefore required a source to contain
`you`, `have`, `vitamin`, `b12`, and `deficiency` near one another. The medical
source correctly contained the last three terms but did not use the
conversational phrasing, so valid evidence was rejected before LLM generation.

### Solution

Question-framing words (`you`, `your`, `have`, `has`, and `if`) were added to
the stopword set. The effective subject is now:

```text
vitamin + b12 + deficiency
```

The live retrieved context passes the grounding gate while the unrelated
kidney-stone test still fails it as intended.

## Validation

Regression coverage is in `tests/test_generation_grounding.py`. It verifies:

- subject terms split across unrelated sources are rejected;
- subject terms far apart in one long source are rejected;
- a genuinely relevant source is accepted;
- conversational query words do not cause false rejection; and
- documented kidney-stone symptoms are extracted with a citation.

Run the tests with:

```powershell
python -m unittest tests.test_generation_grounding -v
```

At the time of this change, all five tests passed. A live retrieval check for
the Vitamin B12 query also returned `LIVE_GATE True`.

## Diagnostic Checklist

When an answer is wrong or unexpectedly says “Not found,” inspect the pipeline
in this order:

1. Confirm the query is complete and correctly spelled.
2. Inspect `Source Chunks` and determine whether they answer the exact subject,
   not merely a related topic.
3. Check whether the correct evidence was retrieved but trimmed out of the
   context excerpt.
4. Print the result of `has_sufficient_context(query, sources)`.
5. If the gate is false, inspect `get_query_subject_terms(query)` for remaining
   conversational or intent words.
6. If the gate is true but the answer is unsupported, check subject proximity
   and whether the LLM is combining claims from different conditions.
7. Add a regression test before changing the gate.

## Design Guidance

Avoid solving grounding problems by merely lowering a retrieval-score
threshold. A similarity score indicates topical closeness, not that a passage
supports the requested claim. Grounding checks should validate the subject and
evidence locally, and deterministic extraction should be used only for narrow,
high-confidence patterns. Broader coverage should eventually use a dedicated
reranker or entailment check between the question, proposed answer, and cited
passage.
