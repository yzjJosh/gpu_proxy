"""Tests for periodic OpenTelemetry gauge snapshots and peak lag tracking."""

from __future__ import annotations

from opentelemetry.sdk.metrics.export import InMemoryMetricReader

from app.telemetry.metrics import (
    ContainerMetricSnapshot,
    MetricsSnapshot,
    ServiceMetricSnapshot,
    record_event_loop_lag_ms,
    register_metrics_instruments,
    update_metrics_snapshot,
)
from app.telemetry.setup import init_telemetry, shutdown_telemetry
from tests.app.conftest import collect_metric_points

_VRAM_USED_MIB = 12288
_VRAM_DOCKER_MIB = 10240
_VRAM_SYSTEM_MIB = 2048
_VRAM_REMAINING_MIB = 8192
_GPU_UTIL_PCT = 67
_TEMPERATURE_C = 71
_POWER_W = 245.5
_GPU_PSTATE = 2
_CONTAINER_LLM_VRAM_MIB = 8192
_CONTAINER_LLM_UTIL_PCT = 55
_CONTAINER_UNMANAGED_VRAM_MIB = 2048
_CONTAINER_UNMANAGED_UTIL_PCT = 12
_LLM_IN_FLIGHT = 2
_WAIT_QUEUE_DEPTH = 1
_WAIT_QUEUE_WAITERS = 3
_FIRST_LAG_MS = 5.0
_PEAK_LAG_MS = 24.5
_LOWER_LAG_MS = 3.0
_NEGATIVE_LAG_MS = -4.0
_FOLLOWUP_LAG_MS = 7.25

_HARDWARE_METRIC_NAMES = frozenset(
    {
        "gpu_proxy.gpu.vram_used_mib",
        "gpu_proxy.gpu.vram_docker_mib",
        "gpu_proxy.gpu.vram_system_mib",
        "gpu_proxy.gpu.vram_effective_remaining_mib",
        "gpu_proxy.gpu.utilization_pct",
        "gpu_proxy.gpu.temperature_c",
        "gpu_proxy.gpu.power_w",
        "gpu_proxy.gpu.pstate",
        "gpu_proxy.container.vram_mib",
        "gpu_proxy.container.utilization_pct",
    }
)


_STATE_METRIC_NAMES = frozenset(
    {
        "gpu_proxy.service.in_flight",
        "gpu_proxy.service.healthy",
        "gpu_proxy.wait_queue.depth",
        "gpu_proxy.wait_queue.waiters",
    }
)


def _build_sample_snapshot(
    *,
    is_poll_failed: bool = False,
    has_gpu_sample: bool = True,
    pstate: int | None = _GPU_PSTATE,
) -> MetricsSnapshot:
    """Build a representative MetricsSnapshot with configured and unmanaged containers."""
    return MetricsSnapshot(
        is_poll_failed=is_poll_failed,
        has_gpu_sample=has_gpu_sample,
        vram_used_mib=_VRAM_USED_MIB,
        vram_docker_mib=_VRAM_DOCKER_MIB,
        vram_system_mib=_VRAM_SYSTEM_MIB,
        vram_effective_remaining_mib=_VRAM_REMAINING_MIB,
        gpu_util_pct=_GPU_UTIL_PCT,
        temperature_c=_TEMPERATURE_C,
        power_w=_POWER_W,
        containers=(
            ContainerMetricSnapshot(
                "llm-container",
                "llm",
                _CONTAINER_LLM_VRAM_MIB,
                _CONTAINER_LLM_UTIL_PCT,
            ),
            ContainerMetricSnapshot(
                "rogue-worker",
                "unmanaged",
                _CONTAINER_UNMANAGED_VRAM_MIB,
                _CONTAINER_UNMANAGED_UTIL_PCT,
            ),
        ),
        services=(
            ServiceMetricSnapshot("llm", _LLM_IN_FLIGHT, True),
            ServiceMetricSnapshot("ocr", 0, False),
        ),
        wait_queue_depth=_WAIT_QUEUE_DEPTH,
        wait_queue_waiters=_WAIT_QUEUE_WAITERS,
        pstate=pstate,
    )


def _extract_service_gauge_values(
    points: dict[str, list[tuple[dict[str, str], int | float]]],
    metric_name: str,
) -> dict[str, int | float]:
    """Map service name to gauge value for a per-service metric."""
    return {attrs["service"]: value for attrs, value in points[metric_name]}


def _extract_container_gauge_values(
    points: dict[str, list[tuple[dict[str, str], int | float]]],
    metric_name: str,
) -> dict[tuple[str, str], int | float]:
    """Map container and service name to gauge value for a per-container metric."""
    return {
        (attrs["container"], attrs["service"]): value
        for attrs, value in points[metric_name]
    }


class TestMetricsInstruments:
    """Tests for periodic observable gauges, poll-failure gating, and peak lag."""

    async def test_register_is_noop_when_telemetry_disabled(self) -> None:
        """Calling register_metrics_instruments while disabled raises no error."""
        await shutdown_telemetry()
        register_metrics_instruments()

    async def test_before_any_snapshot_or_lag_sample_omits_optional_gauges(
        self, metric_reader: InMemoryMetricReader
    ) -> None:
        """Before any snapshot or lag ping arrives, only poll_failed=1 is emitted."""
        register_metrics_instruments()
        points = collect_metric_points(metric_reader)

        assert points["gpu_proxy.gpu.poll_failed"] == [({}, 1)]
        assert _HARDWARE_METRIC_NAMES.isdisjoint(points)
        assert _STATE_METRIC_NAMES.isdisjoint(points)
        assert "gpu_proxy.event_loop.lag_ms" not in points

    async def test_healthy_snapshot_exports_hardware_container_service_and_queue_gauges(
        self, metric_reader: InMemoryMetricReader
    ) -> None:
        """A valid GPU snapshot emits all hardware, container, service, and queue gauges."""
        register_metrics_instruments()
        update_metrics_snapshot(_build_sample_snapshot())
        points = collect_metric_points(metric_reader)

        assert points["gpu_proxy.gpu.poll_failed"] == [({}, 0)]
        assert points["gpu_proxy.gpu.vram_used_mib"] == [({}, _VRAM_USED_MIB)]
        assert points["gpu_proxy.gpu.vram_docker_mib"] == [({}, _VRAM_DOCKER_MIB)]
        assert points["gpu_proxy.gpu.vram_system_mib"] == [({}, _VRAM_SYSTEM_MIB)]
        assert points["gpu_proxy.gpu.vram_effective_remaining_mib"] == [
            ({}, _VRAM_REMAINING_MIB)
        ]
        assert points["gpu_proxy.gpu.utilization_pct"] == [({}, _GPU_UTIL_PCT)]
        assert points["gpu_proxy.gpu.temperature_c"] == [({}, _TEMPERATURE_C)]
        assert points["gpu_proxy.gpu.power_w"] == [({}, _POWER_W)]
        assert points["gpu_proxy.gpu.pstate"] == [({}, _GPU_PSTATE)]

        assert _extract_container_gauge_values(
            points, "gpu_proxy.container.vram_mib"
        ) == {
            ("llm-container", "llm"): _CONTAINER_LLM_VRAM_MIB,
            ("rogue-worker", "unmanaged"): _CONTAINER_UNMANAGED_VRAM_MIB,
        }
        assert _extract_container_gauge_values(
            points, "gpu_proxy.container.utilization_pct"
        ) == {
            ("llm-container", "llm"): _CONTAINER_LLM_UTIL_PCT,
            ("rogue-worker", "unmanaged"): _CONTAINER_UNMANAGED_UTIL_PCT,
        }
        assert _extract_service_gauge_values(points, "gpu_proxy.service.in_flight") == {
            "llm": _LLM_IN_FLIGHT,
            "ocr": 0,
        }
        assert _extract_service_gauge_values(points, "gpu_proxy.service.healthy") == {
            "llm": 1,
            "ocr": 0,
        }
        assert points["gpu_proxy.wait_queue.depth"] == [({}, _WAIT_QUEUE_DEPTH)]
        assert points["gpu_proxy.wait_queue.waiters"] == [({}, _WAIT_QUEUE_WAITERS)]
        assert "gpu_proxy.event_loop.lag_ms" not in points

    async def test_poll_failed_omits_hardware_and_container_gauges_but_keeps_service_gauges(
        self, metric_reader: InMemoryMetricReader
    ) -> None:
        """Failed NVML polls emit poll_failed=1 and omit hardware and container gauges."""
        register_metrics_instruments()
        update_metrics_snapshot(
            _build_sample_snapshot(is_poll_failed=True, has_gpu_sample=True)
        )
        points = collect_metric_points(metric_reader)

        assert points["gpu_proxy.gpu.poll_failed"] == [({}, 1)]
        assert _HARDWARE_METRIC_NAMES.isdisjoint(points)
        assert _extract_service_gauge_values(points, "gpu_proxy.service.healthy") == {
            "llm": 1,
            "ocr": 0,
        }
        assert points["gpu_proxy.wait_queue.depth"] == [({}, _WAIT_QUEUE_DEPTH)]
        assert points["gpu_proxy.wait_queue.waiters"] == [({}, _WAIT_QUEUE_WAITERS)]

    async def test_missing_gpu_sample_omits_hardware_gauges_and_sets_poll_failed(
        self, metric_reader: InMemoryMetricReader
    ) -> None:
        """Before any GPU sample arrives, hardware gauges are omitted and poll_failed is 1."""
        register_metrics_instruments()
        update_metrics_snapshot(
            _build_sample_snapshot(is_poll_failed=False, has_gpu_sample=False)
        )
        points = collect_metric_points(metric_reader)

        assert points["gpu_proxy.gpu.poll_failed"] == [({}, 1)]
        assert _HARDWARE_METRIC_NAMES.isdisjoint(points)

    async def test_missing_pstate_omits_only_pstate_gauge(
        self, metric_reader: InMemoryMetricReader
    ) -> None:
        """When pstate is unknown, only the pstate gauge is omitted."""
        register_metrics_instruments()
        update_metrics_snapshot(_build_sample_snapshot(pstate=None))
        points = collect_metric_points(metric_reader)

        assert points["gpu_proxy.gpu.poll_failed"] == [({}, 0)]
        assert points["gpu_proxy.gpu.utilization_pct"] == [({}, _GPU_UTIL_PCT)]
        assert "gpu_proxy.gpu.pstate" not in points

    async def test_peak_event_loop_lag_survives_snapshot_updates_and_resets_per_scrape(
        self, metric_reader: InMemoryMetricReader
    ) -> None:
        """Peak lag is preserved across snapshot swaps and resets to 0.0 after each scrape."""
        register_metrics_instruments()
        update_metrics_snapshot(_build_sample_snapshot())
        record_event_loop_lag_ms(_FIRST_LAG_MS)
        record_event_loop_lag_ms(_PEAK_LAG_MS)
        record_event_loop_lag_ms(_LOWER_LAG_MS)
        record_event_loop_lag_ms(_NEGATIVE_LAG_MS)

        # Replacing the snapshot before scrape must not clobber the peak lag.
        update_metrics_snapshot(_build_sample_snapshot(is_poll_failed=True))

        first_scrape = collect_metric_points(metric_reader)
        assert first_scrape["gpu_proxy.event_loop.lag_ms"] == [({}, _PEAK_LAG_MS)]

        second_scrape = collect_metric_points(metric_reader)
        assert second_scrape["gpu_proxy.event_loop.lag_ms"] == [({}, 0.0)]

        record_event_loop_lag_ms(_FOLLOWUP_LAG_MS)
        third_scrape = collect_metric_points(metric_reader)
        assert third_scrape["gpu_proxy.event_loop.lag_ms"] == [({}, _FOLLOWUP_LAG_MS)]

    async def test_shutdown_clears_snapshot_and_lag_state_for_next_lifecycle(
        self,
    ) -> None:
        """Shutting down telemetry clears snapshot and lag state before a fresh start."""
        first_reader = InMemoryMetricReader()
        init_telemetry(None, metric_reader=first_reader)
        try:
            register_metrics_instruments()
            update_metrics_snapshot(_build_sample_snapshot())
            record_event_loop_lag_ms(_PEAK_LAG_MS)
        finally:
            await shutdown_telemetry()

        second_reader = InMemoryMetricReader()
        init_telemetry(None, metric_reader=second_reader)
        try:
            register_metrics_instruments()
            points = collect_metric_points(second_reader)
            assert points["gpu_proxy.gpu.poll_failed"] == [({}, 1)]
            assert _HARDWARE_METRIC_NAMES.isdisjoint(points)
            assert _STATE_METRIC_NAMES.isdisjoint(points)
            assert "gpu_proxy.event_loop.lag_ms" not in points
        finally:
            await shutdown_telemetry()
