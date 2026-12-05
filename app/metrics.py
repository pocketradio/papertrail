from prometheus_client import Counter, Gauge, Histogram

ingest_jobs_total = Counter(
    "papertrail_ingest_jobs_total",
    "Ingestion jobs by final status.",
    ["status"],
)
ingest_duration_seconds = Histogram(
    "papertrail_ingest_duration_seconds",
    "Total ingestion duration.",
)
indexed_papers = Gauge(
    "papertrail_indexed_papers",
    "Number of indexed papers.",
)
indexed_chunks = Gauge(
    "papertrail_indexed_chunks",
    "Number of indexed chunks.",
)
query_requests_total = Counter(
    "papertrail_query_requests_total",
    "Query requests by retrieval mode and outcome.",
    ["mode", "outcome"],
)
query_latency_seconds = Histogram(
    "papertrail_query_latency_seconds",
    "End-to-end query latency by retrieval mode.",
    ["mode"],
)
query_retrieved_chunks = Histogram(
    "papertrail_query_retrieved_chunks",
    "Retrieved chunk count per query.",
    ["mode"],
)
answer_refusals_total = Counter(
    "papertrail_answer_refusals_total",
    "Answers refused because evidence was insufficient.",
)
citation_results_total = Counter(
    "papertrail_citation_results_total",
    "Citation markers by validation status.",
    ["status"],
)

