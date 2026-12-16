# Methods

This file defines every metric and protocol the results in `RESULTS.md` use. If a definition
here and the code disagree, the code is the reference and this file is the bug.

## Pipeline

1. **Ingest** (`filings-qa ingest`): downloads each filing's primary HTML document from SEC
   EDGAR. Filings are the most recent N per form type for each CIK in `configs/corpus.json`
   (2 × 10-K, 1 × 10-Q per company where available). Every download's SHA-256 is recorded in
   `configs/corpus_manifest.json`.
   Requests carry `SEC_USER_AGENT`, are throttled to at most ~6.7 requests/s (SEC's ceiling is
   10 requests/s), retry 429/5xx with exponential backoff, and are cached on disk.
2. **Process** (`filings-qa process`): inline-XBRL HTML → text. Hidden `ix:header` facts are
   dropped. Each table row becomes one line with cells joined by ` | `, and currency and
   punctuation-only cells removed, so numbers stay attached to their row labels. Text is split
   into sections at `Part I`/`Part II` and `Item N[A-C]` headings. A heading must be followed by
   a capital letter (or a `|` cell separator), which rejects cross-references such as
   "Item 7 of this report".
3. **Chunk** (`filings-qa index`): lines are packed into chunks of at most `W` words with `O`
   words of overlap. A chunk never crosses a section boundary. A line longer than `W` is split
   into word windows. Chunk sets used: `w128o16`, `w256o32` (default), `w512o64`.
4. **Embed and store**: each chunk is embedded with `BAAI/bge-small-en-v1.5` (384 dimensions,
   normalised, bge query prefix applied to queries) and stored in Postgres with pgvector. Each
   embedder gets its own `emb_<name>_<dim>` table with an HNSW index. At this corpus size the
   planner uses an exact scan, which takes a few milliseconds.
5. **Retrieve**:
   * `bm25`: Okapi BM25 (k1 = 1.5, b = 0.75) over lower-cased alphanumeric tokens, stopwords
     removed. IDF uses the Lucene form `log(1 + (N - df + 0.5) / (df + 0.5))`.
   * `dense`: exact cosine similarity via pgvector `<=>`.
   * `hybrid`: reciprocal-rank fusion of the BM25 and dense top-`candidate_k` lists,
     `score(d) = Σ 1 / (60 + rank_i(d))`.
   * Optional rerank: the top `candidate_k` (50) fused candidates are re-scored by a
     cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and reordered.
6. **Generate**: the top 5 chunks go into a prompt as `<source id=n label=...>` blocks, with the
   question in `<question>`. The system prompt requires `[n]` citations and an explicit
   "cannot find" answer when the sources do not contain the answer. Backends:
   * `mock` (default, offline): an extractive generator. It picks the two sentences with the
     highest IDF-weighted term overlap with the question and cites their source. It reads the
     same prompt the real model receives.
   * `anthropic`: Messages API over httpx (no SDK), model `claude-haiku-5-5`,
     `anthropic-version: 2026-10-21`. Retries 429/408/409/5xx. Refusals return empty text with
     `stop_reason: refusal`. Implemented and unit-tested against a mock transport. **Not run
     against the live API** (see LIMITATIONS).
7. **Verify**: `check_faithfulness` (see below) and citation-index validation.

## Evaluation set

`eval/questions.jsonl`: 106 questions, each with
* `evidence`: one or more `(accession, quote)` pairs. Each quote is copied from the processed
  text of that filing.
* `answer_keys`: strings a correct answer must contain. Each one must occur inside an evidence
  quote.

`filings-qa validate-eval` checks every quote and every key mechanically, after normalisation
(lower-case, curly quotes and dashes folded, whitespace collapsed, commas removed for keys).
A failure is a non-zero exit. The current set passes with 0 problems (116 quotes, 125 keys).

Categories: `numeric` (a figure from a table or sentence), `narrative` (business description),
`risk` (risk-factor or competition language), `comparison` (needs quotes from two filings).

Passage coverage is measured per chunk set. A quote is **covered** by a chunk when the
normalised chunk contains the normalised quote and the chunk comes from the same filing.
A quote that spans a chunk boundary can be uncoverable in a given chunk set. That is counted,
not hidden.

## Metrics

Let `E` be a question's evidence quotes and `R` the ranked chunk list returned by retrieval
(depth 50).

* **recall@k** = mean over questions of |{e ∈ E covered by top-k of R}| / |E|.
  Averaged over questions (macro average).
* **full-hit@k**: fraction of questions where *every* evidence quote is covered by the top k.
* **reciprocal rank (MRR)**: 1 / r, where r is the first rank at which any evidence quote is
  covered; 0 if none is covered within depth 50. Reported as the mean over questions.
* **answer-key hit**: fraction of questions where every answer key occurs in the generated
  answer (case-folded, commas removed).
* **faithfulness** (`generation/faithfulness.py`, a lexical proxy, **not** an entailment model).
  For each answer sentence that makes a claim (abstentions excluded):
  1. it must cite at least one valid source index;
  2. at least 60% of its content terms must occur in the cited sources;
  3. every number in it must occur in the cited sources (after `$383,285` → `383285`).
  Faithfulness of an answer = supported claims / claims. The reported score is the mean over
  questions that made at least one claim. The 60% threshold was fixed before any run and not
  tuned. Blind spots: paraphrases can be marked unsupported, and a sentence can pass with the
  right words and numbers in the wrong relation.
* **Latency**: wall-clock per query, from the start of retrieval to the end of generation,
  after one warm-up query per run. Reported as p50 and p95 over the question set.
* **Cost per query**: `input_tokens × $0.10/MTok + output_tokens × $0.50/MTok`, Claude Haiku 5.5
  list price for prompts up to 100K tokens (fetched from the Anthropic pricing page on
  2026-12-16). Prompts over 100K tokens use the higher long-context rates. For the mock backend,
  tokens are estimated at 4 characters per token and flagged as estimates. Embedding and
  reranking run locally, so they carry no per-query cost.
* **Confidence intervals**: percentile bootstrap, 1000 resamples, seed 0, 95%, for recall@5 and
  MRR.

## Reproducibility

* Every run writes `eval/results/<name>.json`: the exact command line, config, dataset SHA-256,
  per-question records (retrieved ids, metrics, answers, timings), aggregates, Python and
  platform, and the run time.
* `docs/RESULTS.md` is generated from those JSON files by `make report`. It is not edited by hand.
* The retrieval stack is deterministic given the models: BM25 is exact, pgvector is an exact
  scan, the mock generator is deterministic, and sentence-transformers inference on CPU is
  deterministic for a fixed model revision. Hugging Face hub calls are disabled during eval
  (`HF_HUB_OFFLINE=1`) so the run uses the cached weights.
