"""Start a service's container on demand before traffic reaches it."""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable, NamedTuple, TypedDict, override

from aiodocker.docker import Docker
from opentelemetry.trace import Span, Status, StatusCode
from app.config import ServiceConfig
from app.plugins.base import PluginBase
from app.telemetry.tracing import record_exception, set_current_span_attributes, start_span

_logger = logging.getLogger(__name__)

__all__ = ["LazyStartContainer"]
_DEFAULT_START_TIMEOUT = 120.0
_HEALTH_POLL_INTERVAL = 1.0


class _ContainerState(TypedDict, total=False):
    Running: bool
    StartedAt: str
    Health: dict[str, str | int]


class _ContainerInfo(TypedDict):
    State: _ContainerState


def _is_ready(data: _ContainerInfo) -> bool:
    """A container is ready when it runs and, if health-checked, reports healthy."""
    state = data["State"]
    if not state["Running"]:
        return False
    health = state.get("Health")
    return health is None or health.get("Status") == "healthy"


def _ready_deadline(data: _ContainerInfo, timeout: float) -> datetime | None:
    """End of the container's current start attempt, from its last start time."""
    started_at = data["State"].get("StartedAt")
    if not isinstance(started_at, str):
        return None
    try:
        return datetime.fromisoformat(started_at) + timedelta(seconds=timeout)
    except ValueError:
        return None


# The plugin manager loads this module with spec.loader.exec_module and finds the
# class by name from config, so no production file imports it.
# lint-skip: coding.exported-api-unused
class LazyStartContainer(PluginBase):
    """Brings the service's container up before traffic is dispatched to it.

    prepare_target passes through when the container already runs (and is
    healthy, when it has a healthcheck). Otherwise the container is started
    and polled until it is ready or the global start deadline elapses. The
    deadline is the container's last start time plus start_timeout, so it is
    shared by every request: follow-ups wait only the remaining time and
    pass straight through once it has passed.
    """

    def __init__(
        self, config: dict, service_config: ServiceConfig | None = None
    ) -> None:
        super().__init__(config, service_config)
        self._start_timeout: float = float(
            config.get("start_timeout", _DEFAULT_START_TIMEOUT)
        )
        self._lock = asyncio.Lock()

    @override
    def name(self) -> str:
        return self.config.get("name", "lazy_start_container")

    @override
    async def prepare_target(self, request_id: int, _path: str) -> None:
        service = self.service_config
        if service is None or not service.container:
            return
        async with self._lock:
            await self._ensure_running(service.container, request_id)

    class _ReadinessResult(NamedTuple):
        is_ready: bool
        is_timeout: bool

    def _build_base_span_attributes(
        self, container: str, is_initially_stopped: bool
    ) -> dict[str, str | int | float]:
        attrs: dict[str, str | int | float] = {
            "gpu_proxy.container": container,
            "gpu_proxy.lazy_start.was_stopped": is_initially_stopped,
            "gpu_proxy.lazy_start.start_timeout_s": self._start_timeout,
        }
        if self.service_config is not None:
            attrs["gpu_proxy.service"] = self.service_config.name
        return attrs

    def _record_precheck_failure(self, container: str, exc: Exception) -> None:
        error_attrs = self._build_base_span_attributes(container, False)
        error_attrs["gpu_proxy.lazy_start.is_ready"] = False
        error_attrs["gpu_proxy.lazy_start.is_timeout"] = False
        with start_span("gpu_proxy.lazy_start", attributes=error_attrs):
            record_exception(exc)

    async def _wait_until_container_ready(
        self,
        container: str,
        initial_data: _ContainerInfo,
        show_container: Callable[[], Awaitable[_ContainerInfo]],
        span: Span,
    ) -> _ReadinessResult:
        deadline = _ready_deadline(initial_data, self._start_timeout)
        if deadline is None:
            _logger.warning(
                "Container %s has no readable start time; forwarding anyway",
                container,
            )
            return self._ReadinessResult(is_ready=False, is_timeout=False)
        data = initial_data
        while not _is_ready(data):
            if datetime.now(timezone.utc) >= deadline:
                span.set_status(Status(StatusCode.ERROR, "container start timed out"))
                _logger.warning(
                    "Container %s not ready within %ss of its start; forwarding anyway",
                    container,
                    self._start_timeout,
                )
                return self._ReadinessResult(is_ready=False, is_timeout=True)
            await asyncio.sleep(_HEALTH_POLL_INTERVAL)
            data = await show_container()
        return self._ReadinessResult(is_ready=True, is_timeout=False)

    async def _ensure_running(self, container: str, request_id: int) -> None:
        async with Docker() as docker:
            try:
                target = await docker.containers.get(container)
                data = await target.show()
            except Exception as exc:
                self._record_precheck_failure(container, exc)
                raise

            if _is_ready(data):
                return

            is_initially_stopped = not data["State"]["Running"]
            span_attrs = self._build_base_span_attributes(container, is_initially_stopped)
            with start_span("gpu_proxy.lazy_start", attributes=span_attrs) as span:
                readiness = self._ReadinessResult(is_ready=False, is_timeout=False)
                try:
                    if is_initially_stopped:
                        _logger.info(
                            "Starting container %s for request %d", container, request_id
                        )
                        await target.start()
                        data = await target.show()
                    readiness = await self._wait_until_container_ready(
                        container, data, target.show, span
                    )
                finally:
                    set_current_span_attributes(
                        {
                            "gpu_proxy.lazy_start.is_ready": readiness.is_ready,
                            "gpu_proxy.lazy_start.is_timeout": readiness.is_timeout,
                        }
                    )
