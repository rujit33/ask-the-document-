# Ask the Documents — Tavor Trail Gear RAG Service

A bilingual (English/Hebrew) RAG service built with FastAPI over 12 Markdown
help-centre documents, using persistent ChromaDB storage, Gemini embeddings and
answer generation, and an evaluation suite covering `questions.json`.

## Setup and run

Requires **Python 3.10+**.

**macOS / Linux:**

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env            # add your real GEMINI_API_KEY in .env
.venv/bin/python scripts/ingest.py
.venv/bin/uvicorn app.main:app --port 8000
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env     # add your real GEMINI_API_KEY in .env
.venv\Scripts\python.exe scripts/ingest.py
.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Then call `POST /ask`:

```bash
# macOS / Linux
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How much does standard delivery cost?"}'
```

```powershell
# Windows PowerShell (use curl.exe; `curl` is an alias for Invoke-WebRequest)
curl.exe -X POST http://127.0.0.1:8000/ask `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"How much does standard delivery cost?\"}"
```

Interactive API docs are also available at `http://127.0.0.1:8000/docs`.

The first `scripts/ingest.py` run builds the persistent index in `data/`; later
runs (including API startup) reuse unchanged chunks and only re-embed new or
edited ones.

## Evaluation (Stretch item)

```bash
# macOS / Linux
.venv/bin/python scripts/evaluate_retrieval.py
.venv/bin/python scripts/evaluate_answers.py
```

```powershell
# Windows PowerShell
.venv\Scripts\python.exe scripts/evaluate_retrieval.py
.venv\Scripts\python.exe scripts/evaluate_answers.py
```

Reports are written to `data/retrieval_eval.json` and `data/answer_eval.json`
using the unmodified `questions.json` in the repository root, including the
Hebrew, cross-language (English question → Hebrew document), and unanswerable
cases.

**Unit tests** (mocked, no API key required):

```powershell
.venv\Scripts\python.exe -m pytest -q
```

**Live tests** (opt-in, requires `GEMINI_API_KEY`):

```powershell
$env:RUN_LIVE_PIPELINE_TESTS="1"
.venv\Scripts\python.exe -m pytest tests/test_live_pipeline.py -v
```

## Design

- **Embedding model — `gemini-embedding-001` (3072 dims):** Chosen because it
  supports English and Hebrew in a single shared multilingual vector space
  (enabling cross-language retrieval without translating queries), provides
  separate `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` task types, runs on the
  free Gemini API tier, and requires no local GPU. Requests are batched (up to
  100 texts per call) and 429/5xx retries honor Google's `RetryInfo.retryDelay`.
- **Vector store — persistent ChromaDB (`data/`, cosine distance):** Chosen
  because it runs embedded in-process with zero external services or GPU
  requirements, persists cleanly to disk, and supports fast metadata-backed
  upserts and deletions. Collection `chunks` stores chunk IDs (`<filename>#<n>`),
  original passage text, and metadata (`chunk_id`, `document`, `language`,
  `heading`) alongside the `embedding_model` name so a model switch triggers a
  clean rebuild.
- **LLM — `gemini-3.5-flash-lite` (`temperature=0`):** Chosen for low latency,
  free-tier availability, strong English and Hebrew fluency (including answering
  in English from Hebrew source passages), and native Pydantic-backed structured
  JSON output (`response_schema`). Like embeddings, 429/5xx retries honor
  Google's `RetryInfo.retryDelay`.
- **Chunking:** Markdown headings and paragraphs are preserved; contiguous
  lists and Markdown tables are kept intact. Paragraphs within a section are
  packed up to ~350 estimated tokens, producing **107 chunks** across the 12
  documents. Each chunk carries its full heading trail (e.g.
  `Shipping Policy > Delivery inside Israel > Standard delivery`). The heading
  trail is prepended both during embedding and in the LLM prompt so short or
  label-dependent passages (like bare prices or workshop bullets) remain
  retrievable and unambiguous.
- **Ingestion:** Incremental and idempotent — compares the corpus to stored
  text and metadata, reuses unchanged chunks, re-embeds edited ones, deletes
  stale IDs, rebuilds on model changes or `--rebuild`, and verifies the final
  ID set and count.
- **Retrieval:** Top-6 passages by cosine similarity (top-5 for retrieval
  metrics) with **no language filter**, allowing English questions to surface
  Hebrew passages and vice versa.
- **Grounded answering & API:** FastAPI exposes `POST /ask` with strict
  Pydantic validation. The LLM receives only the numbered retrieved passages
  (with document names and heading trails) and returns structured JSON
  (`answerable`, `answer`, `supporting_passages`). Source records are rebuilt
  deterministically in code from the cited passage numbers (deduplicated,
  ranked best-first, capped at 5) so the API can never hallucinate a filename
  or passage.

## Results

Live evaluation run against the supplied root `questions.json` using
`gemini-embedding-001`, `gemini-3.5-flash-lite`, and all 107 indexed chunks.
Latency varies with free-tier throttling; accuracy was stable across runs.

Retrieval (5 answerable questions; `q6` excluded):

| Metric                 |     Value |
| ---------------------- | --------: |
| Recall@1               |     1.000 |
| Recall@3               |     1.000 |
| Recall@5               |     1.000 |
| MRR                    |     1.000 |
| Mean retrieval latency | 3390.5 ms |

End-to-end answers:

| Metric               |     Value |
| -------------------- | --------: |
| Passed               |     6 / 6 |
| Answerable accuracy  |     1.000 |
| Source accuracy      |     1.000 |
| Language consistency |     1.000 |
| Factual accuracy     |     1.000 |
| Grounding accuracy   |     1.000 |
| Mean retrieval time  | 6508.4 ms |
| Mean answer time     | 2161.3 ms |
| Mean total time      | 8669.7 ms |

| ID  | Question                                                                    | Answerable | Source                       | System answer                                                           | Correct |
| --- | --------------------------------------------------------------------------- | ---------- | ---------------------------- | ----------------------------------------------------------------------- | ------- |
| q1  | How much does standard delivery cost, and from what order value is it free? | Yes        | en_02_shipping_policy.md     | Standard delivery costs 25 NIS and is free for orders above 349 NIS.    | Yes     |
| q2  | I am a Summit Club member. How many days do I have to return an item?       | Yes        | en_03_returns_and_refunds.md | As a Summit Club member, you have a 30-day window to return an item.    | Yes     |
| q3  | מה שעות הפתיחה של הסניף בבאר שבע ביום שלישי?                                | Yes        | he_01_branches_and_pickup.md | שעות הפתיחה של סניף באר שבע בימים ראשון עד חמישי הן מ-9:30 עד 19:00.    | Yes     |
| q4  | כמה עולה להשכיר אוהל זוגי ליום, ומה תקופת ההשכרה המינימלית?                 | Yes        | he_04_gear_rental.md         | עלות השכרת אוהל זוגי היא 60 ₪ ליום, ותקופת ההשכרה המינימלית היא 2 ימים. | Yes     |
| q5  | How much does it cost to replace a zipper at the repair lab?                | Yes        | he_03_repair_lab.md          | Replacing a zipper at the repair lab costs 90 NIS.                      | Yes     |
| q6  | What is the purchase price of the Ridgeline Aravah 2 tent?                  | No         | —                            | I could not find that in the documents.                                 | Yes     |

The answer evaluator uses normalized heuristics rather than exact string
matching: numeric key facts (including a small Hebrew number-word map),
source-document attribution, answerability, response language, and verifying
that numbers in the answer appear in the retrieved context.

## Decision log

1. **Heading-aware chunks in both embeddings and prompts.** The help-centre
   pages are short, and several sections only identify their topic in the
   heading (for example, `Standard delivery` vs. `Express delivery`, or the
   individual Hebrew workshop names). Storing the heading trail in metadata and
   including it in both the embedded text and the LLM prompt keeps those
   passages retrievable and prevents the model from confusing bare prices.
2. **Incremental, verified ingestion instead of a simple non-empty check.**
   Rather than skipping ingestion whenever ChromaDB has any rows, ingestion
   records the embedding model and compares each chunk's text and metadata
   against the corpus. Unchanged chunks are reused with zero API calls, edited
   chunks are re-embedded, stale IDs are deleted, and a model change triggers a
   full rebuild.
3. **Structured JSON output with code-rebuilt sources.** Instead of asking the
   LLM to copy filenames and quote passages verbatim, it returns JSON with
   `answerable`, `answer`, and `supporting_passages` indices. Application code
   maps those indices back to the exact stored chunks so sources are always
   grounded and bounded to at most 5 passages.

**What did not work:** My initial retry logic used short fixed exponential
backoff (`1s`, `2s`). When I ran the first full 107-chunk ingestion on Gemini's
free tier, it hit the per-minute embedding quota limit (~100 requests/min) and
the retries exhausted long before the quota window reset. Reading Google's
`RetryInfo.retryDelay` header/payload (with a small buffer) fixed it — full
ingestion then completed reliably in ~88 seconds, and I applied the same
retry-delay handling to the LLM generation step as well.

## Limitations

- Free-tier Gemini rate limits make a cold rebuild slow (~88 seconds for 107
  chunks) and limit how rapidly back-to-back live evaluations can run.
- The answer evaluator is heuristic rather than an LLM-as-a-judge; a valid
  paraphrase using an unlisted number word could be marked wrong.
- Retrieval uses pure dense vector search with no hybrid BM25 lexical matching
  or cross-encoder reranking, which would help on exact product names or larger
  catalogs.
- Language detection checks for any Hebrew character; a mixed-language query
  (e.g. an English question quoting a single Hebrew word) will be treated as
  Hebrew.
- Chunk IDs are positional within each document (`<filename>#<n>`). Reordering
  sections shifts IDs and causes extra re-embedding on incremental updates.
- ChromaDB runs as a single local file store and `/ask` has no authentication,
  rate limiting, or streaming.

## Time spent

Roughly 4–5 hours total, covering document chunking, Gemini embeddings and
persistent ChromaDB ingestion, grounded answer generation and the FastAPI
endpoint, automated unit tests, the retrieval/answer evaluation scripts, and
documentation.
