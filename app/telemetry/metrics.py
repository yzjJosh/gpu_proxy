"""Periodic proxy hardware, service, and queue gauges."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import NamedTuple

from opentelemetry.metrics import CallbackOptions, Observation

from app.telemetry.setup import get_meter, is_enabled, register_shutdown_callback

__all__ = [
    "ContainerMetricSnapshot",
    "MetricsSnapshot",
    "ServiceMetricSnapshot",
    "record_event_loop_lag_ms",
    "register_metrics_instruments",
    "update_metrics_snapshot",
]

_METER_NAME = "gpu_proxy"


@dataclass(frozen=True)
class ContainerMetricSnapshot:
    """VRAM and GPU utilization for one container at snapshot time."""

    container: str
    service: str
    vram_mib: int
    gpu_util_pct: int = 0


@dataclass(frozen=True)
class ServiceMetricSnapshot:
    """In-flight and health state for one local service at snapshot time."""

    service: str
    in_flight: int
    is_healthy: bool


@dataclass(frozen=True)
class MetricsSnapshot:
    """Immutable proxy hardware, container, service, and queue metrics."""

    is_poll_failed: bool
    has_gpu_sample: bool
    vram_used_mib: int
    vram_docker_mib: int
    vram_system_mib: int
    vram_effective_remaining_mib: int
    gpu_util_pct: int
    temperature_c: int
    power_w: float
    containers: tuple[ContainerMetricSnapshot, ...]
    services: tuple[ServiceMetricSnapshot, ...]
    wait_queue_depth: int
    wait_queue_waiters: int
    pstate: int | None = None


_snapshot_lock = threading.Lock()
_latest_snapshot: MetricsSnapshot | None = None

_lag_lock = threading.Lock()
_peak_event_loop_lag_ms: float = 0.0
_has_event_loop_lag_sample: bool = False


def _reset_metrics_state() -> None:
    global _latest_snapshot, _peak_event_loop_lag_ms, _has_event_loop_lag_sample
    with _snapshot_lock:
        _latest_snapshot = None
    with _lag_lock:
        _peak_event_loop_lag_ms = 0.0
        _has_event_loop_lag_sample = False


register_shutdown_callback(_reset_metrics_state)


def update_metrics_snapshot(snapshot: MetricsSnapshot) -> None:
    """Replace the latest periodic metrics snapshot.

    Args:
        snapshot: Immutable metrics snapshot to expose to metric readers.
    """
    global _latest_snapshot
    with _snapshot_lock:
        _latest_snapshot = snapshot


def record_event_loop_lag_ms(lag_ms: float) -> None:
    """Record an event-loop wake lag sample into the peak lag tracker.

    Args:
        lag_ms: Measured event-loop wake delay in milliseconds.
    """
    global _peak_event_loop_lag_ms, _has_event_loop_lag_sample
    clamped = max(0.0, lag_ms)
    with _lag_lock:
        _peak_event_loop_lag_ms = max(_peak_event_loop_lag_ms, clamped)
        _has_event_loop_lag_sample = True


def _read_snapshot() -> MetricsSnapshot | None:
    with _snapshot_lock:
        return _latest_snapshot


def _has_valid_gpu_sample(snapshot: MetricsSnapshot | None) -> bool:
    return (
        snapshot is not None
        and not snapshot.is_poll_failed
        and snapshot.has_gpu_sample
    )


class _ScalarGaugeSpec(NamedTuple):
    metric_name: str
    unit: str
    description: str
    read_value: Callable[[MetricsSnapshot], int | float | None]


class _CallbackGaugeSpec(NamedTuple):
    metric_name: str
    unit: str
    description: str
    observe: Callable[[CallbackOptions], Iterable[Observation]]


def _build_gpu_scalar_callback(
    read_value: Callable[[MetricsSnapshot], int | float | None],
) -> Callable[[CallbackOptions], Iterable[Observation]]:
    def _callback(_options: CallbackOptions) -> Iterable[Observation]:
        snapshot = _read_snapshot()
        if not _has_valid_gpu_sample(snapshot):
            return []
        value = read_value(snapshot)
        if value is None:
            return []
        return [Observation(value)]

    return _callback


def _build_container_gauge_callback(
    read_value: Callable[[ContainerMetricSnapshot], int | float],
) -> Callable[[CallbackOptions], Iterable[Observation]]:
    def _callback(_options: CallbackOptions) -> Iterable[Observation]:
        snapshot = _read_snapshot()
        if not _has_valid_gpu_sample(snapshot):
            return []
        return [
            Observation(
                read_value(entry),
                {"container": entry.container, "service": entry.service},
            )
            for entry in snapshot.containers
        ]

    return _callback


def _observe_gpu_poll_failed(_options: CallbackOptions) -> Iterable[Observation]:
    snapshot = _read_snapshot()
    is_failed = not _has_valid_gpu_sample(snapshot)
    return [Observation(1 if is_failed else 0)]


def _observe_service_in_flight(_options: CallbackOptions) -> Iterable[Observation]:
    snapshot = _read_snapshot()
    if snapshot is None:
        return []
    return [
        Observation(entry.in_flight, {"service": entry.service})
        for entry in snapshot.services
    ]


def _observe_service_healthy(_options: CallbackOptions) -> Iterable[Observation]:
    snapshot = _read_snapshot()
    if snapshot is None:
        return []
    return [
        Observation(1 if entry.is_healthy else 0, {"service": entry.service})
        for entry in snapshot.services
    ]


def _observe_wait_queue_depth(_options: CallbackOptions) -> Iterable[Observation]:
    snapshot = _read_snapshot()
    if snapshot is None:
        return []
    return [Observation(snapshot.wait_queue_depth)]


def _observe_wait_queue_waiters(_options: CallbackOptions) -> Iterable[Observation]:
    snapshot = _read_snapshot()
    if snapshot is None:
        return []
    return [Observation(snapshot.wait_queue_waiters)]


def _observe_event_loop_lag(_options: CallbackOptions) -> Iterable[Observation]:
    global _peak_event_loop_lag_ms
    with _lag_lock:
        if not _has_event_loop_lag_sample:
            return []
        peak = _peak_event_loop_lag_ms
        _peak_event_loop_lag_ms = 0.0
    return [Observation(peak)]


_GPU_SCALAR_SPECS: tuple[_ScalarGaugeSpec, ...] = (
    _ScalarGaugeSpec(
        "gpu_proxy.gpu.vram_used_mib",
        "MiB",
        "Used GPU VRAM in MiB.",
        lambda snapshot: snapshot.vram_used_mib,
    ),
    _ScalarGaugeSpec(
        "gpu_proxy.gpu.vram_docker_mib",
        "MiB",
        "GPU VRAM held by Docker containers in MiB.",
        lambda snapshot: snapshot.vram_docker_mib,
    ),
    _ScalarGaugeSpec(
        "gpu_proxy.gpu.vram_system_mib",
        "MiB",
        "Non-Docker GPU VRAM in MiB.",
        lambda snapshot: snapshot.vram_system_mib,
    ),
    _ScalarGaugeSpec(
        "gpu_proxy.gpu.vram_effective_remaining_mib",
        "MiB",
        "Effective remaining GPU VRAM budget in MiB.",
        lambda snapshot: snapshot.vram_effective_remaining_mib,
    ),
    _ScalarGaugeSpec(
        "gpu_proxy.gpu.utilization_pct",
        "%",
        "GPU core utilization percentage.",
        lambda snapshot: snapshot.gpu_util_pct,
    ),
    _ScalarGaugeSpec(
        "gpu_proxy.gpu.temperature_c",
        "Cel",
        "GPU temperature in Celsius.",
        lambda snapshot: snapshot.temperature_c,
    ),
    _ScalarGaugeSpec(
        "gpu_proxy.gpu.power_w",
        "W",
        "GPU power draw in Watts.",
        lambda snapshot: snapshot.power_w,
    ),
    _ScalarGaugeSpec(
        "gpu_proxy.gpu.pstate",
        "1",
        "GPU performance state number, lower means higher performance.",
        lambda snapshot: snapshot.pstate,
    ),
)

_STATE_GAUGE_SPECS: tuple[_CallbackGaugeSpec, ...] = (
    _CallbackGaugeSpec(
        "gpu_proxy.gpu.poll_failed",
        "1",
        "One when the last GPU poll failed, zero otherwise.",
        _observe_gpu_poll_failed,
    ),
    _CallbackGaugeSpec(
        "gpu_proxy.container.vram_mib",
        "MiB",
        "VRAM used by each container in MiB.",
        _build_container_gauge_callback(lambda entry: entry.vram_mib),
    ),
    _CallbackGaugeSpec(
        "gpu_proxy.container.utilization_pct",
        "%",
        "GPU core utilization percentage per container.",
        _build_container_gauge_callback(lambda entry: entry.gpu_util_pct),
    ),
    _CallbackGaugeSpec(
        "gpu_proxy.service.in_flight",
        "1",
        "In-flight target requests per local service.",
        _observe_service_in_flight,
    ),
    _CallbackGaugeSpec(
        "gpu_proxy.service.healthy",
        "1",
        "One when a local service is healthy, zero otherwise.",
        _observe_service_healthy,
    ),
    _CallbackGaugeSpec(
        "gpu_proxy.wait_queue.depth",
        "1",
        "Number of distinct services waiting in the VRAM queue.",
        _observe_wait_queue_depth,
    ),
    _CallbackGaugeSpec(
        "gpu_proxy.wait_queue.waiters",
        "1",
        "Total waiting request coroutines across the VRAM queue.",
        _observe_wait_queue_waiters,
    ),
    _CallbackGaugeSpec(
        "gpu_proxy.event_loop.lag_ms",
        "ms",
        "Peak event loop wake lag since the previous export.",
        _observe_event_loop_lag,
    ),
)


def register_metrics_instruments() -> None:
    """Register all periodic observable gauges on the active meter."""
    if not is_enabled():
        return
    meter = get_meter(_METER_NAME)
    for spec in _GPU_SCALAR_SPECS:
        meter.create_observable_gauge(
            name=spec.metric_name,
            callbacks=[_build_gpu_scalar_callback(spec.read_value)],
            unit=spec.unit,
            description=spec.description,
        )
    for spec in _STATE_GAUGE_SPECS:
        meter.create_observable_gauge(
            name=spec.metric_name,
            callbacks=[spec.observe],
            unit=spec.unit,
            description=spec.description,
        )
