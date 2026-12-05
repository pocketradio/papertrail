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

