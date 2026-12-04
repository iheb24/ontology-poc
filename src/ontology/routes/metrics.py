"""Minimal in-memory request metrics. Prometheus export is a v2 concern."""

import threading


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests = 0
        self._by_endpoint: dict[str, int] = {}
        self._by_mode: dict[str, int] = {}
        self._abstentions = 0
        self._latency_sums: dict[str, float] = {}
        self._latency_counts: dict[str, int] = {}

    def record(
        self,
        endpoint: str,
        mode: str,
        latency_ms: dict[str, float],
        abstained: bool,
    ) -> None:
        with self._lock:
            self._requests += 1
            self._by_endpoint[endpoint] = self._by_endpoint.get(endpoint, 0) + 1
            self._by_mode[mode] = self._by_mode.get(mode, 0) + 1
            self._abstentions += int(abstained)
            for stage, ms in latency_ms.items():
                self._latency_sums[stage] = self._latency_sums.get(stage, 0.0) + ms
                self._latency_counts[stage] = self._latency_counts.get(stage, 0) + 1

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "requests_total": self._requests,
                "by_endpoint": dict(self._by_endpoint),
                "by_mode": dict(self._by_mode),
                "abstentions_total": self._abstentions,
                "stage_latency_ms_avg": {
                    stage: round(self._latency_sums[stage] / self._latency_counts[stage], 2)
                    for stage in self._latency_sums
                },
            }
