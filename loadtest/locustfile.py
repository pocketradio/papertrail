from __future__ import annotations

import os

from locust import HttpUser, between, task


class PaperTrailUser(HttpUser):
    wait_time = between(1, 3)
    host = os.getenv("PAPERTRAIL_HOST", "http://localhost:8000")

    @task(4)
    def query_without_generation(self) -> None:
        with self.client.post(
            "/query",
            json={"question": "Which optimizer did they use?", "mode": "hybrid-rerank", "top_k": 5},
            name="query hybrid rerank",
            catch_response=True,
        ) as response:
            if response.status_code not in {200, 503}:
                response.failure(f"unexpected status {response.status_code}")

    @task(1)
    def list_papers(self) -> None:
        self.client.get("/papers", name="list papers")

    @task(1)
    def check_health(self) -> None:
        self.client.get("/health", name="health")
