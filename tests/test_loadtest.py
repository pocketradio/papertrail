from __future__ import annotations

from loadtest.summarize import summarize_stats


def test_load_summary_reports_failures_throughput_and_p95(tmp_path) -> None:
    stats = tmp_path / "stats.csv"
    stats.write_text(
        "Type,Name,Request Count,Failure Count,Average Response Time,95%,Requests/s\n"
        "POST,query,20,2,120,240,4.0\n"
        "GET,health,10,0,10,20,2.0\n"
        ",Aggregated,30,2,80,240,6.0\n",
        encoding="utf-8",
    )

    result = summarize_stats(stats)

    assert result["request_count"] == 30
    assert result["failure_count"] == 2
    assert result["failure_rate"] == 2 / 30
    assert result["throughput_per_second"] == 6.0
    assert result["p95_latency_ms"] == 240.0


def test_load_summary_rejects_empty_stats(tmp_path) -> None:
    stats = tmp_path / "empty.csv"
    stats.write_text("Type,Name,Request Count,Failure Count,95%,Requests/s\n", encoding="utf-8")

    try:
        summarize_stats(stats)
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("empty load statistics should be rejected")
