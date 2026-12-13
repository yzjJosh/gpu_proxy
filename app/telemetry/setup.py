"""OpenTelemetry trace and metric provider lifecycle."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.metrics import Meter, NoOpMeterProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import NoOpTracerProvider, Tracer

from app.config import TelemetryConfig

__all__ = [
    "get_meter",
    "get_tracer",
    "init_telemetry",
    "is_enabled",
    "register_shutdown_callback",
    "shutdown_telemetry",
]

_logger = logging.getLogger("telemetry")

_DEFAULT_SERVICE_NAME = "gpu_proxy"
_DEFAULT_DEPLOYMENT_ENVIRONMENT = "production"
_TRACES_PATH_SUFFIX = "/v1/traces"
_METRICS_PATH_SUFFIX = "/v1/metrics"
_MAX_QUEUE_SIZE = 2048
_SCHEDULE_DELAY_MILLIS = 5000
_MAX_EXPORT_BATCH_SIZE = 512
_DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 5.0
_MILLIS_PER_SECOND = 1000

_NOOP_TRACER_PROVIDER = NoOpTracerProvider()
_NOOP_METER_PROVIDER = NoOpMeterProvider()

_tracer_provider: TracerProvider | None = None
_meter_provider: MeterProvider | None = None
_is_global_tracer_registered = False
_is_global_meter_registered = False
_shutdown_callbacks: list[Callable[[], None]] = []


def register_shutdown_callback(callback: Callable[[], None]) -> Callable[[], None]:
    """Register a callback to run when telemetry shuts down.

    Args:
        callback: Function to call with no arguments during shutdown.

    Returns:
        Function that removes the callback when called.
    """
    _shutdown_callbacks.append(callback)
    is_registered = True

    def _unregister() -> None:
        nonlocal is_registered
        if not is_registered:
            return
        is_registered = False
        if callback in _shutdown_callbacks:
            _shutdown_callbacks.remove(callback)

    return _unregister


def _run_shutdown_callbacks() -> None:
    for callback in list(_shutdown_callbacks):
        try:
            callback()
        except Exception as exc:
            _logger.warning("Telemetry shutdown callback failed: %s", exc)


def _build_resource(config: TelemetryConfig | None) -> Resource:
    service_name = config.service_name if config is not None else _DEFAULT_SERVICE_NAME
    environment = (
        config.deployment_environment
        if config is not None
        else _DEFAULT_DEPLOYMENT_ENVIRONMENT
    )
    return Resource.create(
        {
            "service.name": service_name,
            "deployment.environment.name": environment,
        }
    )


def _build_signal_endpoint(raw_endpoint: str, suffix: str) -> str:
    trimmed = raw_endpoint.strip().rstrip("/")
    if trimmed.endswith(suffix):
        return trimmed
    return f"{trimmed}{suffix}"


def _build_tracer_provider(
    config: TelemetryConfig | None,
    resource: Resource,
    span_exporter: SpanExporter | None,
) -> TracerProvider | None:
    if span_exporter is not None:
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(SimpleSpanProcessor(span_exporter))
        return provider
    if config is None:
        return None
    otlp_exporter = OTLPSpanExporter(
        endpoint=_build_signal_endpoint(config.endpoint, _TRACES_PATH_SUFFIX),
        timeout=config.export_timeout_seconds,
    )
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(
        BatchSpanProcessor(
            otlp_exporter,
            max_queue_size=_MAX_QUEUE_SIZE,
            schedule_delay_millis=_SCHEDULE_DELAY_MILLIS,
            max_export_batch_size=_MAX_EXPORT_BATCH_SIZE,
            export_timeout_millis=config.export_timeout_seconds * _MILLIS_PER_SECOND,
        )
    )
    return provider


def _build_meter_provider(
    config: TelemetryConfig | None,
    resource: Resource,
    metric_reader: MetricReader | None,
) -> MeterProvider | None:
    if metric_reader is not None:
        return MeterProvider(resource=resource, metric_readers=[metric_reader])
    if config is None:
        return None
    otlp_exporter = OTLPMetricExporter(
        endpoint=_build_signal_endpoint(config.endpoint, _METRICS_PATH_SUFFIX),
        timeout=config.export_timeout_seconds,
    )
    reader = PeriodicExportingMetricReader(
        otlp_exporter,
        export_interval_millis=config.metrics_export_interval_seconds * _MILLIS_PER_SECOND,
        export_timeout_millis=config.export_timeout_seconds * _MILLIS_PER_SECOND,
    )
    return MeterProvider(resource=resource, metric_readers=[reader])


def _shutdown_providers_sync(
    tracer_provider: TracerProvider | None,
    meter_provider: MeterProvider | None,
    timeout_millis: int,
) -> None:
    if tracer_provider is not None:
        try:
            tracer_provider.force_flush(timeout_millis=timeout_millis)
        except Exception as exc:
            _logger.warning("Failed to flush tracer provider: %s", exc)
        try:
            tracer_provider.shutdown()
        except Exception as exc:
            _logger.warning("Failed to shut down tracer provider: %s", exc)
    if meter_provider is not None:
        try:
            meter_provider.force_flush(timeout_millis=timeout_millis)
        except Exception as exc:
            _logger.warning("Failed to flush meter provider: %s", exc)
        try:
            meter_provider.shutdown(timeout_millis=timeout_millis)
        except Exception as exc:
            _logger.warning("Failed to shut down meter provider: %s", exc)


def init_telemetry(
    config: TelemetryConfig | None,
    *,
    span_exporter: SpanExporter | None = None,
    metric_reader: MetricReader | None = None,
) -> bool:
    """Start trace and metric providers when configured.

    Args:
        config: Telemetry configuration, or None to stay disabled.
        span_exporter: Optional span exporter for direct export.
        metric_reader: Optional metric reader for direct collection.

    Returns:
        True when telemetry is active after this call, or False when disabled.
    """
    global _tracer_provider, _meter_provider
    global _is_global_tracer_registered, _is_global_meter_registered

    is_injected = span_exporter is not None or metric_reader is not None
    if config is None and not is_injected:
        return False
    if not is_injected and (_tracer_provider is not None or _meter_provider is not None):
        return True
    if is_injected:
        _shutdown_providers_sync(_tracer_provider, _meter_provider, _MILLIS_PER_SECOND)
        _tracer_provider = None
        _meter_provider = None

    resource = _build_resource(config)
    _tracer_provider = _build_tracer_provider(config, resource, span_exporter)
    _meter_provider = _build_meter_provider(config, resource, metric_reader)

    if not is_injected:
        if _tracer_provider is not None and not _is_global_tracer_registered:
            trace.set_tracer_provider(_tracer_provider)
            _is_global_tracer_registered = True
        if _meter_provider is not None and not _is_global_meter_registered:
            metrics.set_meter_provider(_meter_provider)
            _is_global_meter_registered = True
    return True


async def shutdown_telemetry(
    timeout_seconds: float = _DEFAULT_SHUTDOWN_TIMEOUT_SECONDS,
) -> None:
    """Flush pending telemetry and shut down active providers.

    Args:
        timeout_seconds: Maximum time in seconds to wait for flush and shutdown.
    """
    global _tracer_provider, _meter_provider
    tracer_provider = _tracer_provider
    meter_provider = _meter_provider
    _tracer_provider = None
    _meter_provider = None
    try:
        if tracer_provider is None and meter_provider is None:
            return
        timeout_millis = max(1, int(timeout_seconds * _MILLIS_PER_SECOND))
        try:
            await asyncio.wait_for(
                asyncio.to_thread(
                    _shutdown_providers_sync,
                    tracer_provider,
                    meter_provider,
                    timeout_millis,
                ),
                timeout=timeout_seconds,
            )
        except TimeoutError:
            _logger.warning("Telemetry shutdown timed out after %.1fs", timeout_seconds)
    finally:
        _run_shutdown_callbacks()


def is_enabled() -> bool:
    """Return whether a trace or metric provider is active."""
    return _tracer_provider is not None or _meter_provider is not None


def get_tracer(name: str) -> Tracer:
    """Return a tracer from the active provider, or a no-op tracer when disabled.

    Args:
        name: Instrumentation scope name.

    Returns:
        A tracer instance.
    """
    if _tracer_provider is not None:
        return _tracer_provider.get_tracer(name)
    return _NOOP_TRACER_PROVIDER.get_tracer(name)


def get_meter(name: str) -> Meter:
    """Return a meter from the active provider, or a no-op meter when disabled.

    Args:
        name: Instrumentation scope name.

    Returns:
        A meter instance.
    """
    if _meter_provider is not None:
        return _meter_provider.get_meter(name)
    return _NOOP_METER_PROVIDER.get_meter(name)
