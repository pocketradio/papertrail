# PaperTrail build plan

PaperTrail will be built as a local research-paper question-answering service. It will index arXiv PDFs, retrieve grounded passages, answer with page and section citations, refuse unsupported questions, and report real retrieval and evaluation results.

The work will proceed in six phases. Each phase ends with tests, a smoke test, user-run experiments, and a review. Implementation does not begin until the user explicitly starts it.

## Agreed decisions

- Inference is fully local through Ollama.
- The primary generator is `qwen3.5:4b`.
- No Anthropic, Bedrock, OpenAI, Ollama Cloud, or paid inference service is allowed.
- The public arXiv metadata feed is allowed for titles, authors, abstracts, and dates.
- PDF parsing, embeddings, reranking, and generation remain local.
- The project must look human-written. Source code, names, comments, docs, examples, test data, and commit messages must read like deliberate work by a human engineer. They must not contain AI self-references, prompt traces, assistant language, generated filler, or wording that suggests the project was produced by an AI system.
- `agent.md` contains the general engineering and Git rules.
- The user runs trials, observes behavior, supplies feedback, and manually verifies evaluation data. The coding agent writes the code and tests.
- No commit is made until the user explicitly asks for it after a completed phase.
- No push is made without explicit approval.

## Phase 1: parsing spike

### Purpose

Validate the highest-risk part of the system before building retrieval: page-preserving PDF extraction and section detection.

### Agent work

- Parse three real arXiv papers.
- Preserve page numbers for every extracted block.
- Detect sections and headings.
- Handle two-column layouts.
- Drop references and obvious headers and footers.
- Preserve tables and equations as extracted text.
- Log pages with very little text.
- Add parser fixtures and unit tests.
- Add a small inspection command that prints sections, page ranges, and text previews.

### User experiments

Choose or approve three papers, including one difficult two-column paper with tables. Try papers with appendices, unusual headings, equations, and low-text or scanned pages. Inspect the printed section and page output and report wrong boundaries or missing text.

### Planned checks

```powershell
pytest -q
python -m app.ingest.inspect <paper-or-pdf>
```

### Acceptance

Headings are mostly correct, references are dropped, page numbers are right, and the extracted text is reliable enough to support later citations. If the parser fails, the parser strategy is corrected before proceeding.

## Phase 2: service skeleton and ingestion

### Purpose

Create the smallest working service and index real papers end to end.

### Agent work

- Add Docker Compose for the API, worker, Redis, Qdrant, Prometheus, and Grafana.
- Add FastAPI configuration, lifespan handling, health checks, and metrics exposure.
- Add arXiv metadata-feed access and PDF downloading with throttling and retries.
- Add section-aware chunking with page and paper metadata.
- Add local dense and sparse embeddings.
- Add Qdrant indexing and payload indexes.
- Add Redis job state and idempotent re-ingestion.
- Add paper listing, status, and deletion endpoints.

### User experiments

Start and stop services, inspect logs, submit one paper, submit three papers, submit an invalid ID, submit the same ID twice, stop the worker during a job, and inspect job state and chunk counts.

### Planned checks

```powershell
docker compose up --build
docker compose ps
docker compose logs -f api
docker compose logs -f worker
curl.exe http://localhost:8000/health
pytest -q
```

### Acceptance

The stack starts, health checks work, three papers finish ingestion, repeated ingestion replaces old chunks, and Qdrant payloads contain paper, section, and page metadata.

## Phase 3: independent retrieval modes

### Purpose

Build and inspect each retrieval stage separately so the evaluation can explain where results came from.

### Agent work

- Add local dense retrieval.
- Add local BM25-style sparse retrieval.
- Add reciprocal-rank fusion with unit tests.
- Add hybrid retrieval and local reranking.
- Add paper filters and mode dispatch.
- Add per-stage timing.
- Keep every stage directly callable for ablations.

### User experiments

Try exact terms, paraphrases, numerical questions, section-specific questions, irrelevant questions, paper filters, and different `top_k` values. Compare the returned chunks, ranks, scores, and timings across all modes.

### Planned checks

```powershell
curl.exe -X POST http://localhost:8000/query `
  -H "Content-Type: application/json" `
  -d '{"question":"Which optimizer did they use?","mode":"bm25","generate":false}'
pytest -q
```

### Acceptance

BM25, dense, hybrid, and hybrid-rerank return plausible chunks with populated timings. Fusion deduplicates by chunk ID and its tests pass.

## Phase 4: local Qwen generation and citations

### Purpose

Turn retrieved passages into concise, grounded answers without using a hosted model.

### Agent work

- Integrate local Ollama inference with `qwen3.5:4b` as the default model.
- Keep the model name configurable for later free local comparisons.
- Add a system prompt that treats PDF text as data, requires citations, and returns `NOT_FOUND` when the context is insufficient.
- Add citation marker parsing and citation-to-chunk mapping.
- Add no-match gating and invalid-citation handling.
- Add local retry and timeout behavior.
- Add tests for exact answers, refusals, malformed markers, and prompt-injection-like PDF text.

### User experiments

Try answerable, unanswerable, numerical, multi-page, misleading, and prompt-injection-like questions. Repeat questions to observe consistency. Inspect whether every answer points to the correct paper section and page.

### Acceptance

Known questions produce concise answers with valid page-grounded citations. Unsupported questions are refused. Invalid citation markers are removed or reported and never silently treated as valid evidence.

## Phase 5: metrics, dashboard, and evaluation

### Purpose

Make performance and answer quality measurable without inventing results.

### Agent work

- Add all specified Prometheus counters, histograms, and gauges.
- Expose worker metrics.
- Provision Prometheus and Grafana automatically.
- Add the question schema and drafting helper.
- Add a human-verification workflow for gold pages.
- Add Recall@5, MRR@10, latency, refusal, citation, and threshold-calibration calculations.
- Generate `eval/results.json` and `eval/results.md` from actual runs.

### User experiments

Review and correct the drafted questions and gold pages. Run batches of queries, inspect Grafana, stop services to create errors, compare cache behavior, and test refusal thresholds.

### Planned checks

```powershell
python -m eval.draft_questions
python -m eval.run_eval
pytest -q
```

### Acceptance

The evaluation produces real results, breaks them down by question type, reports refusal and citation accuracy, and Grafana panels show data without manual setup.

## Phase 6: load testing, hardening, and handoff

### Purpose

Measure the service under realistic local load and document what was actually built.

### Agent work

- Add Locust scenarios.
- Add startup, shutdown, retry, and failure handling.
- Record measured throughput and p95 latency.
- Complete the README with an architecture diagram, quickstart, evaluation table, dashboard placeholder, decisions, and limitations.
- Add final regression and smoke checks.

### User experiments

Increase concurrent users, query during ingestion, stop Redis or Qdrant, try multiple API containers, compare cold and warm behavior, and review whether the documentation claims only measured results.

### Planned checks

```powershell
locust -f loadtest/locustfile.py --host http://localhost:8000
pytest -q
```

### Acceptance

The documented stack starts with `docker compose up`, tests pass, evaluation results are generated, load results are recorded, and limitations are stated honestly.

## Phase review and Git workflow

At the end of every phase:

1. The agent reports changed files and test results.
2. The agent gives the user exact commands to run.
3. The user tries normal and failure cases.
4. The user reports observations.
5. The agent fixes issues or records limitations.
6. The user explicitly authorizes commits for the completed phase.

The agent must not commit before step 6. After approval, the phase may be split into multiple coherent commits. The number of commits follows the logical units of the work; it is not fixed at one per phase and must not be inflated with trivial changes. Each commit contains only related work from that phase. Commit messages are one lowercase line, natural, lowercase, descriptive, and varied; they must not all begin with the same word such as `added`. They contain no type prefix or co-author trailer. Pushes require separate explicit approval.

## Out of scope

- UI or frontend
- authentication
- multi-tenancy
- query decomposition
- OCR for scanned PDFs
- table structure extraction
- streaming responses
- Kubernetes manifests
- fine-tuning
- hosted or paid model inference
