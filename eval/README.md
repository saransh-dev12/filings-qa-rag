# Evaluation set

* `questions.jsonl`: 106 labelled questions over the filings in `configs/corpus.json`.
* `fixtures/`: a small CI fixture (one filing's processed text and the 8 questions whose
  evidence lies entirely in it). Built by `make ci-fixture`.
* `ci_thresholds.json`: regression floors checked by `make eval-ci`.
* `results/`: per-run JSON written by `make eval-all`. `docs/RESULTS.md` is generated from them.

## Schema

One JSON object per line:

| field | meaning |
|---|---|
| `id` | unique slug, `<company>[<year>][q]-<topic>` or `cmp-…` for comparisons |
| `question` | the question, phrased as a user would ask it |
| `category` | `numeric`, `narrative`, `risk` or `comparison` |
| `evidence` | list of `{accession, quote}`. Each quote is copied from that filing's processed text |
| `answer_keys` | strings the answer must contain. Each must occur inside an evidence quote |
| `notes` | free text (currently unused) |

Accessions are EDGAR accession numbers (public identifiers).

## How the labels were made

1. Filings were ingested and parsed (`make ingest process`).
2. For each filing, the processed text was searched for figures and sentences (`grep`-style
   searches on the section text). A candidate was kept when it answers a plausible question,
   and the column headers or surrounding sentences show what the figure means.
3. The question was written in plain language. The quote is the verbatim row or sentence. The
   answer keys are the figure or phrase a correct answer must contain.
4. Column semantics were checked against the header rows where the table is ambiguous (for
   example the JPMorgan 10-Q quarterly table: Q3 2026, Q3 2025, change, nine months 2026,
   nine months 2025, change). Where a column order could not be confirmed from the text, the
   item was dropped.
5. `filings-qa validate-eval` checks mechanically that every quote is present in the named
   filing and every answer key is present in its evidence. The current set has 0 problems.

## What this does and does not establish

* **Established**: every gold quote and answer key occurs in the ingested filing text, and each
  question's evidence is in the corpus.
* **Not established**: that every question is a good question, that no label is wrong, or that
  a second annotator would agree. The labels were written by a single annotator (an automated
  coding agent working from the filing text, not a human expert) and were not double-labelled.
  Treat the metrics as measurements of this label set, with the uncertainty in
  `docs/LIMITATIONS.md`.
* The phrasing of many questions reuses the filing's own vocabulary. This favours lexical
  retrieval (BM25). A paraphrase-heavy set would likely rank the methods differently.

## Adding questions

Append a line, then run `make validate-eval`. A new question needs its quotes to be exact
substrings of the processed text. Use `grep`-style search on `data/processed/documents.jsonl`
to find them. Re-run `make eval-all` and `make report`, and note the change in the commit
message, since metric values will move.
