"""Tests for the app.main entry point."""

from __future__ import annotations

import asyncio
import gzip
import signal
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import Callable, Iterator, NamedTuple, override
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server
from wsgiref.types import StartResponse, WSGIEnvironment

import aiohttp
import pytest
from aiohttp import web
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
from opentelemetry.proto.trace.v1.trace_pb2 import Span as ProtoSpan
from opentelemetry.proto.trace.v1.trace_pb2 import Status as ProtoStatus

from app.config import ConfigError
from app.main import main
from app.telemetry.setup import is_enabled

_EXPECTED_PORT = 18080
_SHUTDOWN_WAIT_TIMEOUT_S = 5.0
_LAG_WAIT_TIMEOUT_S = 15.0
_TELEMETRY_EXPORT_INTERVAL_S = 60
_TELEMETRY_TIMEOUT_S = 2
_WATCHDOG_PING_INTERVAL_S = 5.0
_SIMULATED_LAG_S = 0.025
_SIMULATED_LAG_MS = 25.0
_LAG_TOLERANCE_MS = 1.0
_STALL_TIMEOUT_S = 0.05
_STALL_WAIT_S = 0.2
_DEFAULT_WATCHDOG_TIMEOUT_S = 60.0
_WATCHDOG_THREAD_NAME = "loop-watchdog"


class _FakeServer:
    """Stand-in server handle for TCPSite construction."""


@dataclass
class _FakeServerState:
    """Shared state recorded by the stubbed aiohttp runner and site."""

    started: asyncio.Event = field(default_factory=asyncio.Event)
    cleanup_called: bool = False
    setup_error: Exception | None = None


_SERVER_STATE = _FakeServerState()


class _FakeRunner(web.AppRunner):
    """Stubbed aiohttp AppRunner that skips binding a listening socket."""

    def __init__(self, app: web.Application, **kwargs: bool) -> None:
        assert kwargs.get("handler_cancellation") is True
        super().__init__(app, **kwargs)

    @override
    async def setup(self) -> None:
        if _SERVER_STATE.setup_error is not None:
            raise _SERVER_STATE.setup_error
        catch_all = [
            route.resource.canonical
            for route in self._app.router.routes()
            if route.method == "*"
        ]
        assert "/{path}" in catch_all
        self._server = _FakeServer()

    @override
    async def cleanup(self) -> None:
        _SERVER_STATE.cleanup_called = True
        if self._server is not None:
            assert isinstance(self._server, _FakeServer)
            await self._cleanup_server()
            self._server = None


class _FakeSite(web.TCPSite):
    """Stubbed aiohttp TCPSite that records when serving begins."""

    def __init__(self, runner: _FakeRunner, host: str, port: int) -> None:
        super().__init__(runner, host, port)

    @override
    async def start(self) -> None:
        assert self._host == "0.0.0.0"
        assert self._port == _EXPECTED_PORT
        catch_all = [
            route.resource.canonical
            for route in self._runner._app.router.routes()
            if route.method == "*"
        ]
        assert "/{path}" in catch_all
        _SERVER_STATE.started.set()


@dataclass
class _SignalRecorder:
    """Captured signal handler registrations and removals on the event loop."""

    installed: dict[signal.Signals, Callable[[], None]] = field(default_factory=dict)
    removed: list[signal.Signals] = field(default_factory=list)


class _ThreadedWSGIServer(ThreadingMixIn, WSGIServer):
    """Multi-threaded WSGI server for local OTLP HTTP requests."""


class _QuietWSGIHandler(WSGIRequestHandler):
    """WSGI handler that suppresses per-request access logs."""

    @override
    def log_message(self, _format: str, *_args: str | int) -> None:
        return


class _LocalOTLPCollector:
    """Local HTTP server that decodes OTLP protobuf trace and metric exports."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spans: list[ProtoSpan] = []
        self._metrics: dict[str, list[int | float]] = {}
        self._server = make_server(
            "127.0.0.1",
            0,
            self._handle_wsgi_request,
            server_class=_ThreadedWSGIServer,
            handler_class=_QuietWSGIHandler,
        )
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def endpoint(self) -> str:
        """Base HTTP URL of the local OTLP collector."""
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def _handle_wsgi_request(
        self, environ: WSGIEnvironment, start_response: StartResponse
    ) -> list[bytes]:
        length = int(environ.get("CONTENT_LENGTH") or "0")
        raw_body = environ["wsgi.input"].read(length)
        if environ.get("HTTP_CONTENT_ENCODING") == "gzip":
            raw_body = gzip.decompress(raw_body)
        path = environ.get("PATH_INFO", "")
        if path == "/v1/traces":
            self._record_trace_payload(raw_body)
            start_response("200 OK", [("Content-Length", "0")])
            return [b""]
        if path == "/v1/metrics":
            self._record_metric_payload(raw_body)
            start_response("200 OK", [("Content-Length", "0")])
            return [b""]
        start_response("404 Not Found", [("Content-Length", "0")])
        return [b""]

    def _record_trace_payload(self, payload: bytes) -> None:
        trace_request = ExportTraceServiceRequest()
        trace_request.ParseFromString(payload)
        with self._lock:
            for resource_spans in trace_request.resource_spans:
                for scope_spans in resource_spans.scope_spans:
                    self._spans.extend(scope_spans.spans)

    def _record_metric_payload(self, payload: bytes) -> None:
        metrics_request = ExportMetricsServiceRequest()
        metrics_request.ParseFromString(payload)
        with self._lock:
            for resource_metrics in metrics_request.resource_metrics:
                for scope_metrics in resource_metrics.scope_metrics:
                    for metric in scope_metrics.metrics:
                        values = self._metrics.setdefault(metric.name, [])
                        for point in metric.gauge.data_points:
                            if point.WhichOneof("value") == "as_double":
                                values.append(point.as_double)
                            else:
                                values.append(point.as_int)

    def find_spans_by_name(self, name: str) -> list[ProtoSpan]:
        """Return received spans matching the given name."""
        with self._lock:
            return [span for span in self._spans if span.name == name]

    def get_metric_names(self) -> set[str]:
        """Return every metric name received by the collector."""
        with self._lock:
            return set(self._metrics)

    def get_metric_values(self, name: str) -> list[int | float]:
        """Return received numeric values for one metric name."""
        with self._lock:
            return list(self._metrics.get(name, []))

    def close(self) -> None:
        """Stop the background HTTP server and join its thread."""
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=_SHUTDOWN_WAIT_TIMEOUT_S)


def _write_config(
    tmp_path: Path,
    telemetry_endpoint: str | None = None,
    unknown_plugin_type: str | None = None,
) -> str:
    """Write a minimal valid config file and return its path."""
    text = (
        f"listen_port: {_EXPECTED_PORT}\n"
        "total_vram_budget: 20480\n"
        "services:\n"
        "  llamacpp-server:\n"
        "    priority: 1\n"
        "    vram_budget: 16384\n"
        "    hostname: llamacpp.local\n"
        "    target: http://127.0.0.1:49863\n"
        "    container: llamacpp-server\n"
    )
    if unknown_plugin_type is not None:
        text += (
            "    plugins:\n"
            "      - missing_plugin\n"
            "plugins:\n"
            "  - name: missing_plugin\n"
            f"    type: {unknown_plugin_type}\n"
        )
    if telemetry_endpoint is not None:
        text += (
            "telemetry:\n"
            f"  endpoint: {telemetry_endpoint}\n"
            f"  metrics_export_interval_seconds: {_TELEMETRY_EXPORT_INTERVAL_S}\n"
            f"  export_timeout_seconds: {_TELEMETRY_TIMEOUT_S}\n"
            f"  shutdown_timeout_seconds: {_TELEMETRY_TIMEOUT_S}\n"
        )
    config_file = tmp_path / "config.yaml"
    config_file.write_text(text)
    return str(config_file)


def _has_live_watchdog_thread() -> bool:
    """Return whether a watchdog thread is currently alive."""
    return any(
        thread.name == _WATCHDOG_THREAD_NAME and thread.is_alive()
        for thread in threading.enumerate()
    )


def _install_signal_recorder(
    monkeypatch: pytest.MonkeyPatch,
    fail_on: signal.Signals | None = None,
) -> _SignalRecorder:
    """Intercept event loop signal registrations and removals."""
    loop = asyncio.get_running_loop()
    recorder = _SignalRecorder()

    def record_add(sig: signal.Signals, callback: Callable[[], None]) -> None:
        if sig == fail_on:
            raise OSError(f"cannot install {sig.name}")
        recorder.installed[sig] = callback

    def record_remove(sig: signal.Signals) -> bool:
        recorder.removed.append(sig)
        return True

    monkeypatch.setattr(loop, "add_signal_handler", record_add)
    monkeypatch.setattr(loop, "remove_signal_handler", record_remove)
    return recorder


def _track_client_sessions(monkeypatch: pytest.MonkeyPatch) -> list[aiohttp.ClientSession]:
    """Record every aiohttp ClientSession created while the test runs."""
    created: list[aiohttp.ClientSession] = []
    real_client_session = aiohttp.ClientSession

    def create_session(
        *,
        timeout: aiohttp.ClientTimeout | None = None,
        connector: aiohttp.TCPConnector | None = None,
    ) -> aiohttp.ClientSession:
        session = real_client_session(timeout=timeout, connector=connector)
        created.append(session)
        return session

    monkeypatch.setattr("app.proxy.ClientSession", create_session)
    return created


def _assert_clean_teardown(
    signals: _SignalRecorder,
    sessions: list[aiohttp.ClientSession],
    otlp_collector: _LocalOTLPCollector,
) -> None:
    """Assert signals, telemetry, watchdog, and proxy sessions are cleaned up."""
    assert set(signals.removed) == {signal.SIGTERM, signal.SIGINT}
    assert is_enabled() is False
    assert _has_live_watchdog_thread() is False
    assert len(sessions) >= 1
    assert all(session.closed for session in sessions)
    assert "gpu_proxy.gpu.poll_failed" in otlp_collector.get_metric_names()


@pytest.fixture
def otlp_collector() -> Iterator[_LocalOTLPCollector]:
    """Run a local OTLP HTTP collector for the duration of one test."""
    collector = _LocalOTLPCollector()
    try:
        yield collector
    finally:
        collector.close()


@pytest.fixture
def fake_server(monkeypatch: pytest.MonkeyPatch) -> _FakeServerState:
    """Replace aiohttp AppRunner and TCPSite with in-memory stubs."""
    global _SERVER_STATE
    _SERVER_STATE = _FakeServerState()
    monkeypatch.setattr(web, "AppRunner", _FakeRunner)
    monkeypatch.setattr(web, "TCPSite", _FakeSite)
    return _SERVER_STATE


async def test_main_reaches_server_loop_and_cleans_up(
    tmp_path: Path, fake_server: _FakeServerState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Start the proxy and server loop, then cancel and clean up."""
    config_path = _write_config(tmp_path)
    monkeypatch.setattr(sys, "argv", ["app.main", config_path])

    task = asyncio.create_task(main())
    try:
        await asyncio.wait_for(fake_server.started.wait(), timeout=_SHUTDOWN_WAIT_TIMEOUT_S)
        assert not task.done()
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    assert fake_server.cleanup_called is True


@pytest.mark.parametrize(
    "shutdown_signal",
    [
        pytest.param(signal.SIGTERM, id="sigterm"),
        pytest.param(signal.SIGINT, id="sigint"),
    ],
)
async def test_signal_triggers_graceful_shutdown_and_flushes_telemetry(
    tmp_path: Path,
    fake_server: _FakeServerState,
    otlp_collector: _LocalOTLPCollector,
    monkeypatch: pytest.MonkeyPatch,
    shutdown_signal: signal.Signals,
) -> None:
    """SIGTERM or SIGINT exits cleanly, stops all services, and flushes telemetry."""
    config_path = _write_config(tmp_path, telemetry_endpoint=otlp_collector.endpoint)
    monkeypatch.setattr(sys, "argv", ["app.main", config_path])
    signals = _install_signal_recorder(monkeypatch)
    sessions = _track_client_sessions(monkeypatch)

    task = asyncio.create_task(main())
    await asyncio.wait_for(fake_server.started.wait(), timeout=_SHUTDOWN_WAIT_TIMEOUT_S)

    assert is_enabled() is True
    assert set(signals.installed) == {signal.SIGTERM, signal.SIGINT}
    assert _has_live_watchdog_thread() is True

    signals.installed[shutdown_signal]()
    await asyncio.wait_for(task, timeout=_SHUTDOWN_WAIT_TIMEOUT_S)

    assert fake_server.cleanup_called is True
    _assert_clean_teardown(signals, sessions, otlp_collector)
    assert "gpu_proxy.service.healthy" in otlp_collector.get_metric_names()


@pytest.mark.parametrize(
    "failure_stage",
    [
        pytest.param("runner_setup", id="runner-setup-fails"),
        pytest.param("web_application", id="web-application-fails"),
    ],
)
async def test_boot_failure_cleans_up_telemetry_watchdog_proxy_and_signals(
    tmp_path: Path,
    fake_server: _FakeServerState,
    otlp_collector: _LocalOTLPCollector,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    """Startup errors still stop watchdog and proxy, remove signals, and flush telemetry."""
    config_path = _write_config(tmp_path, telemetry_endpoint=otlp_collector.endpoint)
    monkeypatch.setattr(sys, "argv", ["app.main", config_path])
    signals = _install_signal_recorder(monkeypatch)
    sessions = _track_client_sessions(monkeypatch)

    if failure_stage == "runner_setup":
        fake_server.setup_error = RuntimeError("bind failed")
        expected_error = "bind failed"
    else:
        def fail_application(*_args: int, **_kwargs: int) -> web.Application:
            raise RuntimeError("proxy boot failed")

        monkeypatch.setattr(web, "Application", fail_application)
        expected_error = "proxy boot failed"

    with pytest.raises(RuntimeError, match=expected_error):
        await main()

    _assert_clean_teardown(signals, sessions, otlp_collector)


async def test_signal_install_failure_removes_installed_signal_and_shuts_down_telemetry(
    tmp_path: Path,
    otlp_collector: _LocalOTLPCollector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Signal registration failure removes earlier signals and shuts down telemetry."""
    config_path = _write_config(tmp_path, telemetry_endpoint=otlp_collector.endpoint)
    monkeypatch.setattr(sys, "argv", ["app.main", config_path])
    signals = _install_signal_recorder(monkeypatch, fail_on=signal.SIGINT)

    with pytest.raises(OSError, match="cannot install SIGINT"):
        await main()

    assert set(signals.installed) == {signal.SIGTERM}
    assert signals.removed == [signal.SIGTERM]
    assert is_enabled() is False
    assert _has_live_watchdog_thread() is False


async def test_plugin_init_failure_cleans_up_signals_and_telemetry(
    tmp_path: Path,
    otlp_collector: _LocalOTLPCollector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plugin setup failure removes signals and shuts down telemetry."""
    config_path = _write_config(
        tmp_path,
        telemetry_endpoint=otlp_collector.endpoint,
        unknown_plugin_type="UnknownPlugin",
    )
    monkeypatch.setattr(sys, "argv", ["app.main", config_path])
    signals = _install_signal_recorder(monkeypatch)

    with pytest.raises(ConfigError, match="Unknown plugin type: UnknownPlugin"):
        await main()

    assert set(signals.installed) == {signal.SIGTERM, signal.SIGINT}
    assert set(signals.removed) == {signal.SIGTERM, signal.SIGINT}
    assert is_enabled() is False
    assert _has_live_watchdog_thread() is False


class _SimulatedLagControls(NamedTuple):
    trigger_lag: asyncio.Event
    lag_recorded: asyncio.Event


def _install_simulated_ping_lag(
    monkeypatch: pytest.MonkeyPatch,
) -> _SimulatedLagControls:
    """Simulate wake lag on the next watchdog ping."""
    loop = asyncio.get_running_loop()
    real_time = loop.time
    real_sleep = asyncio.sleep
    extra_time_s = 0.0
    trigger_lag = asyncio.Event()
    lag_recorded = asyncio.Event()
    has_simulated = False

    def shifted_time() -> float:
        return real_time() + extra_time_s

    async def fast_ping_sleep(delay: float) -> None:
        nonlocal extra_time_s, has_simulated
        if delay == _WATCHDOG_PING_INTERVAL_S and not has_simulated:
            sleep_enter_real = real_time()
            await trigger_lag.wait()
            has_simulated = True
            extra_time_s += (
                _WATCHDOG_PING_INTERVAL_S
                + _SIMULATED_LAG_S
                - (real_time() - sleep_enter_real)
            )
            lag_recorded.set()
            return
        await real_sleep(delay)

    monkeypatch.setattr(loop, "time", shifted_time)
    monkeypatch.setattr(asyncio, "sleep", fast_ping_sleep)
    return _SimulatedLagControls(trigger_lag=trigger_lag, lag_recorded=lag_recorded)


async def test_ping_loop_records_event_loop_lag_into_exported_metrics(
    tmp_path: Path,
    fake_server: _FakeServerState,
    otlp_collector: _LocalOTLPCollector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Watchdog ping loop records wake lag and exports it through registered gauges."""
    config_path = _write_config(tmp_path, telemetry_endpoint=otlp_collector.endpoint)
    monkeypatch.setattr(sys, "argv", ["app.main", config_path])
    signals = _install_signal_recorder(monkeypatch)
    real_sleep = asyncio.sleep
    lag_controls = _install_simulated_ping_lag(monkeypatch)

    task = asyncio.create_task(main())
    try:
        await asyncio.wait_for(fake_server.started.wait(), timeout=_SHUTDOWN_WAIT_TIMEOUT_S)
        lag_controls.trigger_lag.set()
        await asyncio.wait_for(lag_controls.lag_recorded.wait(), timeout=_LAG_WAIT_TIMEOUT_S)
        await real_sleep(0)

        signals.installed[signal.SIGTERM]()
        await asyncio.wait_for(task, timeout=_LAG_WAIT_TIMEOUT_S)
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    lag_values = otlp_collector.get_metric_values("gpu_proxy.event_loop.lag_ms")
    assert len(lag_values) >= 1
    assert max(lag_values) == pytest.approx(_SIMULATED_LAG_MS, abs=_LAG_TOLERANCE_MS)


def _cap_watchdog_wait_timeout(
    monkeypatch: pytest.MonkeyPatch,
    max_timeout_s: float,
) -> None:
    """Limit wait timeout on the watchdog thread."""
    real_wait = threading.Event.wait

    def bounded_wait(self: threading.Event, timeout: float | None = None) -> bool:
        if (
            threading.current_thread().name == _WATCHDOG_THREAD_NAME
            and timeout is not None
        ):
            timeout = min(timeout, max_timeout_s)
        return real_wait(self, timeout=timeout)

    monkeypatch.setattr(threading.Event, "wait", bounded_wait)


def _extract_numeric_span_attributes(span: ProtoSpan) -> dict[str, int | float]:
    """Return numeric attribute values from a span."""
    result: dict[str, int | float] = {}
    for attr in span.attributes:
        kind = attr.value.WhichOneof("value")
        if kind == "double_value":
            result[attr.key] = attr.value.double_value
        elif kind == "int_value":
            result[attr.key] = attr.value.int_value
    return result


async def test_watchdog_stall_emits_error_span_with_timeout(
    tmp_path: Path,
    fake_server: _FakeServerState,
    otlp_collector: _LocalOTLPCollector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled event loop emits an error span with the watchdog timeout."""
    config_path = _write_config(tmp_path, telemetry_endpoint=otlp_collector.endpoint)
    monkeypatch.setattr(sys, "argv", ["app.main", config_path])
    signals = _install_signal_recorder(monkeypatch)
    _cap_watchdog_wait_timeout(monkeypatch, _STALL_TIMEOUT_S)

    task = asyncio.create_task(main())
    await asyncio.wait_for(fake_server.started.wait(), timeout=_SHUTDOWN_WAIT_TIMEOUT_S)
    await asyncio.sleep(_STALL_WAIT_S)

    signals.installed[signal.SIGTERM]()
    await asyncio.wait_for(task, timeout=_SHUTDOWN_WAIT_TIMEOUT_S)

    stall_spans = otlp_collector.find_spans_by_name("gpu_proxy.watchdog_stall")
    assert len(stall_spans) >= 1
    span = stall_spans[0]
    assert span.status.code == ProtoStatus.STATUS_CODE_ERROR
    timeout_attrs = _extract_numeric_span_attributes(span)
    assert timeout_attrs["gpu_proxy.watchdog.timeout_s"] == pytest.approx(
        _DEFAULT_WATCHDOG_TIMEOUT_S
    )
