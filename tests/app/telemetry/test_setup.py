"""Tests for telemetry provider setup, shutdown, and live OTLP export."""

from __future__ import annotations

import asyncio
import socket
import subprocess
import time
from typing import override

import pytest
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.config import TelemetryConfig
from app.telemetry.setup import (
    get_meter,
    get_tracer,
    init_telemetry,
    is_enabled,
    register_shutdown_callback,
    shutdown_telemetry,
)
from tests.app.conftest import collect_metric_points

_DEFAULT_OTLP_HOST = "127.0.0.1"
_DEFAULT_OTLP_PORT = 4318
_DEFAULT_OTLP_ENDPOINT = f"http://{_DEFAULT_OTLP_HOST}:{_DEFAULT_OTLP_PORT}"
_LIVE_SERVICE_NAME = "gpu_proxy_live_test"
_LIVE_SPAN_NAME = "gpu_proxy.live_test_span"
_LIVE_METRIC_NAME = "gpu_proxy.live_test_metric"
_LIVE_METRIC_VALUE = 42.0
_LIVE_EXPORT_INTERVAL_S = 5
_LIVE_EXPORT_TIMEOUT_S = 5
_LIVE_SHUTDOWN_TIMEOUT_S = 5
_LIVE_POLL_DEADLINE_S = 15.0
_LIVE_POLL_INTERVAL_S = 0.5
_LIVE_CONNECT_TIMEOUT_S = 1.0
_SUBPROCESS_TIMEOUT_S = 10.0
_FAST_SHUTDOWN_TIMEOUT_S = 1.0
_FAST_SHUTDOWN_TIMEOUT_MS = 1000.0
_DEFAULT_OTEL_TIMEOUT_MS = 30_000
_DEFAULT_METRIC_FLUSH_TIMEOUT_MS = 10_000
_METRIC_INCREMENT = 3


class _FailingSpanExporter(InMemorySpanExporter):
    """Span exporter that fails during force_flush and shutdown."""

    def __init__(self) -> None:
        super().__init__()
        self.flush_calls: int = 0
        self.shutdown_calls: int = 0

    @override
    def force_flush(self, _timeout_millis: int = _DEFAULT_OTEL_TIMEOUT_MS) -> bool:
        self.flush_calls += 1
        raise RuntimeError("span flush failed")

    @override
    def shutdown(self) -> None:
        self.shutdown_calls += 1
        raise RuntimeError("span shutdown failed")


class _FailingMetricReader(InMemoryMetricReader):
    """Metric reader that fails during force_flush and shutdown."""

    def __init__(self) -> None:
        super().__init__()
        self.flush_calls: int = 0
        self.shutdown_calls: int = 0
        self.flush_timeout_millis: list[float] = []
        self.shutdown_timeout_millis: list[float] = []

    @override
    def force_flush(self, timeout_millis: float = _DEFAULT_METRIC_FLUSH_TIMEOUT_MS) -> bool:
        self.flush_calls += 1
        self.flush_timeout_millis.append(timeout_millis)
        raise RuntimeError("metric flush failed")

    @override
    def shutdown(
        self, timeout_millis: float = _DEFAULT_OTEL_TIMEOUT_MS, **_kwargs: float
    ) -> None:
        self.shutdown_calls += 1
        self.shutdown_timeout_millis.append(timeout_millis)
        raise RuntimeError("metric shutdown failed")


def _assert_single_shutdown_attempt(
    exporter: _FailingSpanExporter, reader: _FailingMetricReader
) -> None:
    """Assert telemetry is disabled and each failing backend ran flush and shutdown once."""
    assert is_enabled() is False
    assert exporter.flush_calls == 1
    assert exporter.shutdown_calls == 1
    assert reader.flush_calls == 1
    assert reader.shutdown_calls == 1


def _is_otlp_endpoint_reachable() -> bool:
    """Return whether the local OTLP HTTP collector port accepts TCP connections."""
    try:
        with socket.create_connection(
            (_DEFAULT_OTLP_HOST, _DEFAULT_OTLP_PORT), timeout=_LIVE_CONNECT_TIMEOUT_S
        ):
            return True
    except OSError:
        return False


def _run_telemetry_psql(sql: str) -> str | None:
    """Execute one SQL statement in the telemetry container and return stdout."""
    try:
        proc = subprocess.run(
            [
                "docker",
                "exec",
                "telemetry",
                "psql",
                "-U",
                "postgres",
                "-d",
                "telemetry",
                "-tAc",
                sql,
            ],
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _query_live_row_counts() -> tuple[int, int]:
    """Return current span and metric row counts for the live test service."""
    span_out = _run_telemetry_psql(
        f"SELECT COUNT(*) FROM telemetry.spans "
        f"WHERE service_name = '{_LIVE_SERVICE_NAME}' AND span_name = '{_LIVE_SPAN_NAME}';"
    )
    metric_out = _run_telemetry_psql(
        f"SELECT COUNT(*) FROM telemetry.metrics "
        f"WHERE service_name = '{_LIVE_SERVICE_NAME}' AND metric_name = '{_LIVE_METRIC_NAME}';"
    )
    return int(span_out or "0"), int(metric_out or "0")


def _delete_live_test_rows() -> None:
    """Remove all test rows for the live test service from TimescaleDB."""
    _run_telemetry_psql(
        f"DELETE FROM telemetry.spans WHERE service_name = '{_LIVE_SERVICE_NAME}';"
    )
    _run_telemetry_psql(
        f"DELETE FROM telemetry.metrics WHERE service_name = '{_LIVE_SERVICE_NAME}';"
    )


class TestTelemetrySetup:
    """Tests for telemetry initialization, provider access, and shutdown."""

    async def test_disabled_by_default_returns_noop_providers(self) -> None:
        """Init with None config stays disabled and yields non-recording providers."""
        await shutdown_telemetry()
        assert init_telemetry(None) is False
        assert is_enabled() is False

        with get_tracer("disabled.test").start_as_current_span("noop.span") as span:
            assert span.is_recording() is False

        counter = get_meter("disabled.test").create_counter("noop.counter")
        counter.add(1)
        await shutdown_telemetry()
        assert is_enabled() is False

    async def test_enabled_with_in_memory_backends_and_resource_attrs(self) -> None:
        """Init with config and injected backends exports spans, metrics, and resource attrs."""
        await shutdown_telemetry()
        config = TelemetryConfig(
            endpoint=_DEFAULT_OTLP_ENDPOINT,
            service_name="custom_gpu_proxy",
            deployment_environment="staging",
        )
        exporter = InMemorySpanExporter()
        reader = InMemoryMetricReader()
        assert init_telemetry(config, span_exporter=exporter, metric_reader=reader) is True
        assert is_enabled() is True
        try:
            with get_tracer("test.scope").start_as_current_span("unit.span"):
                pass
            finished = exporter.get_finished_spans()
            assert [span.name for span in finished] == ["unit.span"]
            assert finished[0].resource.attributes["service.name"] == "custom_gpu_proxy"
            assert finished[0].resource.attributes["deployment.environment.name"] == "staging"

            counter = get_meter("test.scope").create_counter("unit.counter")
            counter.add(_METRIC_INCREMENT)
            assert "unit.counter" in collect_metric_points(reader)
        finally:
            await shutdown_telemetry()
        assert is_enabled() is False

    async def test_reinit_with_injected_exporter_replaces_previous_provider(self) -> None:
        """Calling init_telemetry again with new injected exporters swaps active backends."""
        await shutdown_telemetry()
        first_exporter = InMemorySpanExporter()
        second_exporter = InMemorySpanExporter()
        try:
            assert init_telemetry(None, span_exporter=first_exporter) is True
            with get_tracer("test").start_as_current_span("first.span"):
                pass
            assert [span.name for span in first_exporter.get_finished_spans()] == ["first.span"]

            assert init_telemetry(None, span_exporter=second_exporter) is True
            with get_tracer("test").start_as_current_span("second.span"):
                pass
            assert [span.name for span in second_exporter.get_finished_spans()] == ["second.span"]
            assert [span.name for span in first_exporter.get_finished_spans()] == ["first.span"]
        finally:
            await shutdown_telemetry()

    async def test_shutdown_is_idempotent_and_tolerates_backend_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Shutdown invokes provider shutdown after flush errors and succeeds when repeated."""
        await shutdown_telemetry()
        failing_exporter = _FailingSpanExporter()
        failing_reader = _FailingMetricReader()

        def fail_tracer_flush(
            _provider: TracerProvider, timeout_millis: int = _DEFAULT_OTEL_TIMEOUT_MS
        ) -> bool:
            return failing_exporter.force_flush(timeout_millis)

        monkeypatch.setattr(TracerProvider, "force_flush", fail_tracer_flush)
        assert (
            init_telemetry(
                None,
                span_exporter=failing_exporter,
                metric_reader=failing_reader,
            )
            is True
        )
        assert is_enabled() is True

        await shutdown_telemetry(timeout_seconds=_FAST_SHUTDOWN_TIMEOUT_S)
        _assert_single_shutdown_attempt(failing_exporter, failing_reader)
        assert len(failing_reader.flush_timeout_millis) == 1
        assert 0 < failing_reader.flush_timeout_millis[0] <= _FAST_SHUTDOWN_TIMEOUT_MS
        assert len(failing_reader.shutdown_timeout_millis) == 1
        assert 0 < failing_reader.shutdown_timeout_millis[0] <= _FAST_SHUTDOWN_TIMEOUT_MS

        await shutdown_telemetry(timeout_seconds=_FAST_SHUTDOWN_TIMEOUT_S)
        _assert_single_shutdown_attempt(failing_exporter, failing_reader)

    async def test_shutdown_callbacks_isolate_errors_and_can_be_unregistered(self) -> None:
        """Shutdown runs registered callbacks despite failures and stops after unregister."""
        await shutdown_telemetry()
        events: list[str] = []

        def _record_first() -> None:
            events.append("first")

        def _raise_error() -> None:
            events.append("failing")
            raise RuntimeError("callback boom")

        def _record_after() -> None:
            events.append("after")

        unregister_first = register_shutdown_callback(_record_first)
        unregister_failing = register_shutdown_callback(_raise_error)
        unregister_after = register_shutdown_callback(_record_after)
        try:
            assert init_telemetry(None, span_exporter=InMemorySpanExporter()) is True
            await shutdown_telemetry(timeout_seconds=_FAST_SHUTDOWN_TIMEOUT_S)
            assert events == ["first", "failing", "after"]
        finally:
            unregister_first()
            unregister_failing()
            unregister_after()

        unregister_first()
        unregister_failing()
        unregister_after()
        events.clear()
        await shutdown_telemetry(timeout_seconds=_FAST_SHUTDOWN_TIMEOUT_S)
        assert events == []


@pytest.mark.live
async def test_live_otlp_export_to_timescaledb() -> None:
    """Export one real span and one real metric over OTLP HTTP and verify rows in TimescaleDB."""
    if not _is_otlp_endpoint_reachable():
        pytest.skip(f"OTLP endpoint {_DEFAULT_OTLP_ENDPOINT} is unreachable")
    if _run_telemetry_psql("SELECT 1;") != "1":
        pytest.skip("TimescaleDB in telemetry container is unreachable")

    await shutdown_telemetry()
    _delete_live_test_rows()

    config = TelemetryConfig(
        endpoint=_DEFAULT_OTLP_ENDPOINT,
        service_name=_LIVE_SERVICE_NAME,
        deployment_environment="test",
        metrics_export_interval_seconds=_LIVE_EXPORT_INTERVAL_S,
        export_timeout_seconds=_LIVE_EXPORT_TIMEOUT_S,
        shutdown_timeout_seconds=_LIVE_SHUTDOWN_TIMEOUT_S,
    )
    try:
        assert init_telemetry(config) is True
        with get_tracer("gpu_proxy.live_test").start_as_current_span(_LIVE_SPAN_NAME) as span:
            span.set_attribute("gpu_proxy.live_test", True)
        counter = get_meter("gpu_proxy.live_test").create_counter(_LIVE_METRIC_NAME)
        counter.add(_LIVE_METRIC_VALUE, {"source": "live_test"})

        await shutdown_telemetry(timeout_seconds=float(_LIVE_SHUTDOWN_TIMEOUT_S))
        assert is_enabled() is False

        deadline = time.monotonic() + _LIVE_POLL_DEADLINE_S
        span_count = 0
        metric_count = 0
        while time.monotonic() < deadline:
            span_count, metric_count = _query_live_row_counts()
            if span_count >= 1 and metric_count >= 1:
                break
            await asyncio.sleep(_LIVE_POLL_INTERVAL_S)

        assert span_count >= 1
        assert metric_count >= 1
    finally:
        await shutdown_telemetry()
        _delete_live_test_rows()
        remaining_spans, remaining_metrics = _query_live_row_counts()
        assert remaining_spans == 0
        assert remaining_metrics == 0
