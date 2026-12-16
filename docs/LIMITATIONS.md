# Limitations

What was run, what was not, and what the numbers can and cannot support. Read this before
quoting any figure from `RESULTS.md`.

## Not run, or run only in part

* **The Anthropic generator has not been run against the live API.** `AnthropicLLM` is
  implemented over httpx against the documented Messages API shape. It is unit-tested with a
  mock HTTP transport (request shape, headers, usage parsing, retries, refusals). No API key was
  used and no paid calls were made, so there is **no measured generative answer quality** in
  this repository. The mock backend is extractive and cannot stand in for it.
* **The SEC contact in the User-Agent is a placeholder.** The ingestion run used
  `SEC_USER_AGENT` set to a generic placeholder address. SEC asks automated clients to identify
  a real contact. Before anyone runs `make ingest`, set `SEC_USER_AGENT` to your own name and
  address. The placeholder must not be used for real crawling.
* **No model-size ablation.** The original plan listed "model size" as an ablation. Only the
  chunk-size and reranker ablations were run.
* **No minimal web UI.** The API (`POST /query`) and the CLI are provided. There is no
  front-end.
* **No second annotator.** See `eval/README.md`. Labels were written and checked by one
  automated annotator. They were checked mechanically for presence in the filing text, not for
  correctness of the question-answer pairing.

## Metric validity

* **Faithfulness is a lexical proxy.** It checks that cited sources share content words and
  numbers with each claim. It is not an entailment or NLI judgement. It can miss a faithful
  paraphrase and can pass a sentence that uses the right words and numbers in the wrong relation.
* **Faithfulness is trivially high for the extractive mock.** The mock copies sentences from its
  sources, so its claims are nearly always supported. The `faithfulness` column in `RESULTS.md`
  therefore says almost nothing about the mock's answers and must not be read as a
  generation-quality result.
* **Answer-key hit rate reflects the extractive baseline.** The mock picks sentences by
  term overlap. On this question style it often picks narrative sentences that repeat the
  question's wording, not the table row that holds the figure. That is a weakness of the
  baseline, and the number is a floor for the offline backend, not an estimate of a generative
  model.
* **Small label set.** 106 questions give wide uncertainty. The bootstrap intervals in
  `RESULTS.md` show this. Differences of a few points between configurations are within noise.
* **Lexical overlap of questions and filings.** Many questions reuse the filing's wording, which
  favours BM25. The dense and hybrid rows are therefore not a fair test of semantic retrieval.
  No paraphrase-only subset was built.
* **Coverage is measured by substring.** A gold quote counts as retrieved only if the chunk
  contains it verbatim after normalisation. A chunk that carries the same fact in different
  wording scores 0. A quote that straddles a chunk boundary is uncoverable in that chunk set.
  Each run's JSON records `gold_quotes_unreachable_in_chunk_set` next to `gold_quotes_total`,
  so the ceiling on recall is visible per configuration.

## Corpus

* **14 filings, 5 companies.** AAPL, MSFT, JPM, V, PYPL. Results describe this corpus, not
  SEC filings in general.
* **JPMorgan has one 10-K and one 10-Q, not two 10-Ks.** The second 10-K is not in the recent
  submissions page that the ingester reads. Paging through the submissions index's `files`
  entries was not implemented.
* **Section labels are heuristic.** JPMorgan's 10-K places its financial sections inside the
  annual-report exhibit under headings the parser reads as Items 1 to 1A. Some chunks carry
  misleading section labels. Labels are metadata shown in citations. Retrieval uses chunk text
  only, so retrieval numbers are unaffected.
* **Table parsing flattens layout.** Multi-column financial tables become `label | value | value`
  rows with no column headers. Column meaning must be inferred from the surrounding text. For
  this reason, questions were limited to rows whose column order is clear from the header
  rows or sentences.
* **Filings are a snapshot.** The corpus is what EDGAR returned on the run date. Re-ingesting later
  may pick up newer filings and change the eval set's evidence.

## Environment

* **Hardware.** Apple Silicon Mac, 10 CPU cores, 16 GB RAM, no GPU. Latencies are CPU
  wall-clock, single-query, one warm-up per run. They say nothing about concurrency, GPUs,
  or cloud hardware.
* **Docker.** Docker Desktop was started for this work. The compose database (`pgvector/pgvector:pg16`)
  runs on host port **55432** because a local Postgres already holds 5432 on this machine.
  The API image builds and serves `/health` and BM25 `/query` against that database. The dense
  and reranker paths are not exercised inside the container (its default image has no ML extra).
* **Local Postgres 18.** A throwaway Postgres 18 with pgvector was used early on for setup and
  stopped afterwards. It is not part of the repo.
* **Models are downloaded at first use.** `BAAI/bge-small-en-v1.5` and
  `cross-encoder/ms-marco-MiniLM-L-6-v2` come from the Hugging Face hub. Eval runs set
  `HF_HUB_OFFLINE=1` and use the cached weights. A fresh machine needs network access for the
  first run.
* **CI.** The CI workflow uses the hash embedder, the lexical reranker and the mock LLM, so it
  needs no model downloads or API keys. It has not been run on GitHub from this environment.
  Only the local equivalent (`make lint`, `make test`, `make eval-ci`) was run.

## Cost estimate

* The cost per query uses Claude Haiku 5.5 list prices fetched on 2026-12-16. Prices change.
  Recheck `src/filings_qa/config.py` (`HAIKU_55_PRICE`) before quoting a figure.
* For the mock backend, tokens are approximated at 4 characters per token. These are estimates,
  not billed usage.
* The estimate excludes any batch or caching discount, and any thinking tokens a live run would
  add (they would appear in `usage.output_tokens` and so in the cost if the backend were live).

## Not claimed

* Production readiness, security review, rate limiting, authentication, or multi-tenant use.
* Investment or financial advice from the answers. The system answers questions from filings
  and can be wrong.
* That the eval set is representative of questions real users would ask.
