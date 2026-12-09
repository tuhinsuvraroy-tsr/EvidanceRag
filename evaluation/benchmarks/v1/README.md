# Benchmark v1 — status: INCOMPLETE

This is the benchmark that will support real claims about EvidenceRAG. It is intentionally empty:
ground truth must be written and verified by a human who has read the documents.

## Annotation workflow

1. **Choose the corpus** (10–15 openly licensed papers in a field you know). Record each in
   `corpus_manifest.json` (URL, licence, SHA-256). Put the PDFs in `evaluation/corpus/v1/`.
2. **Write ~50 questions** before looking at system output, covering:
   factual · multi_passage · technical · comparative · numerical · unanswerable (≥ 8, incl. near-misses
   where the topic is present but the specific fact is not).
3. For every answerable question add one or more gold evidence spans:
   `{"document": "file.pdf", "page": 7, "quote": "<copied verbatim from the PDF>", "grade": 2}`
   (grade 2 = essential, 1 = partially useful). Quotes may be short; they must be exact.
4. Assign ~15 questions to `"split": "dev"` (for tuning thresholds/prompts) and the rest to `"test"`
   (only for final reporting). Never tune on `test`.
5. Set `"verified_by": "<your initials>"` only after re-checking the question, answer and quote.
6. Validate: `evidencerag-eval validate evaluation/benchmarks/v1/questions.jsonl`.
   The runner fails loudly if any quote cannot be found in the extracted text — fix the quote, or
   note an extraction problem (that itself is a finding).
7. Bump `version` whenever questions change; results always record the benchmark version.

## Example line

```json
{"id": "Q001", "question": "Which dataset is used for evaluation?", "category": "factual", "difficulty": "easy",
 "answerable": true, "expected_answer": "…", "evidence": [{"document": "paper-a.pdf", "page": 6,
 "quote": "We evaluate on …", "grade": 2}], "split": "test", "verified_by": null, "notes": ""}
```
