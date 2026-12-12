# Matat Multilingual RAG

A bilingual (English/Hebrew) RAG system over 12 Markdown documents, with a
persistent ChromaDB index, Gemini embeddings and answer generation, retrieval
and answer evaluations, and a FastAPI `/ask` endpoint.

## Setup and run

Run from the repository root on Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env   # then put your real GEMINI_API_KEY in .env
.venv\Scripts\python.exe scripts/ingest.py
.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Then call the API:

```powershell
curl -X POST http://127.0.0.1:8000/ask `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"How much does standard delivery cost?\"}"
```

or you can visit 
http://127.0.0.1:8000/docs

The first ingestion builds the index; later runs reuse unchanged chunks and only
re-embed new or edited ones.

## Evaluation

```powershell
.venv\Scripts\python.exe scripts/evaluate_retrieval.py
.venv\Scripts\python.exe scripts/evaluate_answers.py
```

Reports are written to `data/retrieval_eval.json` and `data/answer_eval.json`.
The scripts use the exact questions in `questions.json` in the repository root,
including the cross-language cases and the unanswerable question.

Tests (mocked, no Gemini calls):

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m pytest tests/embeddings_tests.py -o "python_files=*_tests.py" -q
```

Live tests are opt-in:

```powershell
$env:RUN_LIVE_PIPELINE_TESTS="1"
.venv\Scripts\python.exe -m pytest tests/test_live_pipeline.py -v

$env:RUN_LIVE_EMBEDDING_TESTS="1"
.venv\Scripts\python.exe tests/embeddings_tests.py
```

## Design

- **Chunking:** Markdown headings and paragraphs are preserved. Paragraphs are
  packed to roughly 350 tokens, and each chunk stores its document filename,
  language, heading trail, and original text. The heading trail is prepended to
  the text only for embedding, so a bare price like `25 NIS` is still retrievable.
  The 12 documents produce **107 chunks**.
- **Embeddings:** `gemini-embedding-001`, 3072 dimensions, using
  `RETRIEVAL_DOCUMENT` for chunks and `RETRIEVAL_QUERY` for questions. Requests
  are batched (100 texts per request), and 429/5xx retries honor Google's
  `RetryInfo.retryDelay` when present.
- **Vector store:** persistent ChromaDB in `data/`, cosine distance, collection
  `chunks`. Chunk IDs are `<filename>#<n>`; metadata also carries the chunk ID,
  filename, language, and heading. Original text is stored as the Chroma
  document.
- **Ingestion:** compares the corpus to stored text/metadata, reuses unchanged
  chunks, re-embeds edited ones, removes stale IDs, rebuilds when the embedding
  model changes, and verifies the final ID set and count. A rerun with no changes
  embeds nothing.
- **Retrieval:** top-6 by default (top-5 for the retrieval metrics), with no
  language filter, so English questions can retrieve Hebrew passages.
- **Answering:** `gemini-3.5-flash-lite` receives only the numbered passages. It
  returns strict JSON with `answerable`, `answer`, and supporting passage
  numbers. Answers are written in the question's language; source records are
  rebuilt in code from the cited passage numbers rather than trusted from the
  model's text.
- **API:** FastAPI `POST /ask` with Pydantic validation. Startup ensures the
  index exists.

## Results

Live run on 2026-12-12 using the supplied root `questions.json`,
`gemini-embedding-001`, `gemini-3.5-flash-lite`, and 107 indexed chunks.
Latency varies with free-tier throttling; accuracy was stable across runs.

Retrieval (5 answerable questions; q6 excluded):

| Metric | Value |
|---|---:|
| Recall@1 | 1.000 |
| Recall@3 | 1.000 |
| Recall@5 | 1.000 |
| MRR | 1.000 |
| Mean retrieval latency | 3390.5 ms |

End-to-end answers:

| Metric | Value |
|---|---:|
| Passed | 6 / 6 |
| Answerable accuracy | 1.000 |
| Source accuracy | 1.000 |
| Language consistency | 1.000 |
| Factual accuracy | 1.000 |
| Grounding accuracy | 1.000 |
| Mean retrieval time | 6508.4 ms |
| Mean answer time | 2161.3 ms |
| Mean total time | 8669.7 ms |

| ID | Question | Answerable | Source | System answer | Correct |
|---|---|---|---|---|---|
| q1 | How much does standard delivery cost, and from what order value is it free? | Yes | en_02_shipping_policy.md | Standard delivery costs 25 NIS and is free for orders above 349 NIS. | Yes |
| q2 | I am a Summit Club member. How many days do I have to return an item? | Yes | en_03_returns_and_refunds.md | As a Summit Club member, you have a 30-day window to return an item. | Yes |
| q3 | מה שעות הפתיחה של הסניף בבאר שבע ביום שלישי? | Yes | he_01_branches_and_pickup.md | שעות הפתיחה של הסניף בבאר שבע בימים ראשון עד חמישי הן מ-9:30 עד 19:00. | Yes |
| q4 | כמה עולה להשכיר אוהל זוגי ליום, ומה תקופת ההשכרה המינימלית? | Yes | he_04_gear_rental.md | עלות השכרת אוהל זוגי היא 60 ₪ ליום, ותקופת ההשכרה המינימלית היא 2 ימים. | Yes |
| q5 | How much does it cost to replace a zipper at the repair lab? | Yes | he_03_repair_lab.md | Replacing a zipper at the repair lab costs 90 NIS. | Yes |
| q6 | What is the purchase price of the Ridgeline Aravah 2 tent? | No | — | I could not find that in the documents. | Yes |

The answer checks are heuristic, not just exact matching: numeric key facts
(plus a small Hebrew numeral map), source-document attribution, answerability,
response language, and whether answer numbers appear in the retrieved passages.

## Decision log

1. **Heading-aware chunks, heading-aware embeddings.** The documents are short
   policy pages, and many facts only make sense under their heading. I kept the
   heading trail in the chunk metadata and prepended it to the embedding text.
   This makes a passage like "Costs 25 NIS" retrievable as a shipping answer
   instead of a generic price sentence.
2. **Incremental ingestion instead of "the index is non-empty, so reuse it".**
   The store records the embedding model and each chunk's text/metadata. A rerun
   reuses only unchanged chunks, re-embeds edited ones, deletes stale IDs, and
   verifies that the final ID set equals the corpus. A full rebuild is reserved
   for a model change or an explicit `--rebuild`.
3. **Structured LLM output, deterministic sources.** The model returns JSON with
   supporting passage numbers. Code maps those numbers back to the exact stored
   chunks, so the API cannot report a source document or passage the model
   invented.

**What did not work:** the original retry used fixed 1s/2s exponential backoff.
The first full 107-chunk ingestion hit the free-tier limit (about 100 embedding
requests per minute), and the short retries exhausted before the window reset. I
changed the retry to read Google's `RetryInfo.retryDelay` (with a small margin);
the full ingestion then completed in about 88 seconds. The live pipeline test
still uses a 29-chunk subset to keep its footprint small.

## Limitations

- The free Gemini tier makes a full rebuild slow (about 88 seconds here) and
  limits how often the live evaluations can be repeated.
- The answer evaluator is deliberately simple. Numeric facts and source
  attribution are checked mechanically; a correct paraphrase that replaces a
  numeral with an unlisted word could be marked wrong. It is not an LLM judge.
- Six questions are enough to catch pipeline breaks, not to prove general
  retrieval quality. There is no reranker, query expansion, or relevance
  threshold.
- ChromaDB runs as a single local node; the API has no authentication, rate
  limiting, or streaming. `/ask` is synchronous.
- Chunk IDs are positional within a document. Editing a document's structure can
  shift IDs; ingestion handles the resulting changed/stale chunks by comparing
  content, but it does not preserve stable semantic IDs across reorganizations.

## Time spent

Roughly 3.5 hours of focused work, including the existing module review, the
persistent store and ingestion changes, evaluation code and tests, the live
ingestion/evaluation runs, the final root-dataset rerun, and this README.
