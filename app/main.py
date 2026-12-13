"""Entry point for GPU Priority Proxy.

Loaded by the systemd unit: ExecStart=python3 -m app.main
"""

import asyncio
import logging
import signal
import sys
from pathlib import Path

from aiohttp import web
from opentelemetry.trace import Status, StatusCode

from app.config import load_config
from app.gpu_monitor import RealClock
from app.plugins.manager import PluginManager
from app.proxy import GpuPriorityProxy
from app.telemetry.metrics import record_event_loop_lag_ms, register_metrics_instruments
from app.telemetry.setup import init_telemetry, shutdown_telemetry
from app.telemetry.tracing import start_span
from app.watchdog import EventLoopWatchdog

_WATCHDOG_PING_INTERVAL_SECONDS = 5.0
_MILLIS_PER_SECOND = 1000.0
_CLIENT_MAX_SIZE_BYTES = 500 * 1024**2
_DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 5.0
_SHUTDOWN_SIGNALS = (signal.SIGTERM, signal.SIGINT)


def _record_watchdog_stall(timeout_s: float) -> None:
    with start_span(
        "gpu_proxy.watchdog_stall",
        attributes={"gpu_proxy.watchdog.timeout_s": timeout_s},
    ) as span:
        span.set_status(Status(StatusCode.ERROR, "event loop stalled"))


def _install_signal_handlers(
    loop: asyncio.AbstractEventLoop,
    stop_event: asyncio.Event,
    installed: list[signal.Signals],
) -> None:
    for sig in _SHUTDOWN_SIGNALS:
        try:
            loop.add_signal_handler(sig, stop_event.set)
            installed.append(sig)
        except (NotImplementedError, RuntimeError):
            pass


def _remove_signal_handlers(
    loop: asyncio.AbstractEventLoop,
    installed: list[signal.Signals],
) -> None:
    for sig in installed:
        try:
            loop.remove_signal_handler(sig)
        except (NotImplementedError, RuntimeError):
            pass


async def _ping_watchdog(watchdog: EventLoopWatchdog) -> None:
    loop = asyncio.get_running_loop()
    while True:
        watchdog.ping()
        expected_wake = loop.time() + _WATCHDOG_PING_INTERVAL_SECONDS
        await asyncio.sleep(_WATCHDOG_PING_INTERVAL_SECONDS)
        lag_ms = max(0.0, (loop.time() - expected_wake) * _MILLIS_PER_SECOND)
        record_event_loop_lag_ms(lag_ms)


async def _run_server(
    app: web.Application,
    port: int,
    stop_event: asyncio.Event,
) -> None:
    runner = web.AppRunner(app, handler_cancellation=True)
    try:
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", port)
        await site.start()
        await stop_event.wait()
    except KeyboardInterrupt:
        pass
    finally:
        await runner.cleanup()


def _configure_logging(level_name: str) -> None:
    log_level = logging.getLevelName(level_name.upper())
    if log_level is None:
        logging.getLogger().warning("Invalid log_level '%s', defaulting to INFO", level_name)
        log_level = logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    logging.getLogger().setLevel(log_level)
    logging.getLogger("aiohttp").setLevel(log_level)


async def _shutdown_runtime(
    loop: asyncio.AbstractEventLoop,
    installed_signals: list[signal.Signals],
    ping_task: asyncio.Task[None] | None,
    watchdog: EventLoopWatchdog | None,
    proxy: GpuPriorityProxy | None,
    shutdown_timeout: float,
) -> None:
    try:
        _remove_signal_handlers(loop, installed_signals)
        if ping_task is not None:
            ping_task.cancel()
            try:
                await ping_task
            except asyncio.CancelledError:
                pass
        if watchdog is not None:
            watchdog.stop()
        if proxy is not None:
            await proxy.stop()
    finally:
        await shutdown_telemetry(timeout_seconds=shutdown_timeout)


async def main() -> None:
    """Load config, start telemetry and proxy, and serve until shutdown."""
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    config = load_config(config_path)
    _configure_logging(config.log_level)

    shutdown_timeout = (
        config.telemetry.shutdown_timeout_seconds
        if config.telemetry is not None
        else _DEFAULT_SHUTDOWN_TIMEOUT_SECONDS
    )
    loop = asyncio.get_running_loop()
    installed_signals: list[signal.Signals] = []
    proxy: GpuPriorityProxy | None = None
    watchdog: EventLoopWatchdog | None = None
    ping_task: asyncio.Task[None] | None = None

    init_telemetry(config.telemetry)
    try:
        stop_event = asyncio.Event()
        _install_signal_handlers(loop, stop_event, installed_signals)
        proxy = GpuPriorityProxy(config, clock=RealClock())
        watchdog = EventLoopWatchdog(on_stall=_record_watchdog_stall)

        register_metrics_instruments()
        plugins_dir = str(Path(__file__).parent / "plugins")
        plugin_manager = PluginManager(
            plugins_dir, config, dashboard_refresh_fn=proxy.schedule_dashboard_update
        )
        proxy.set_plugin_manager(plugin_manager)

        watchdog.start()
        ping_task = asyncio.create_task(_ping_watchdog(watchdog))

        await proxy.start()

        app = web.Application(client_max_size=_CLIENT_MAX_SIZE_BYTES)
        app.router.add_route("*", "/{path:.*}", proxy.proxy_handler)

        await _run_server(app, config.listen_port, stop_event)
    finally:
        await _shutdown_runtime(
            loop, installed_signals, ping_task, watchdog, proxy, shutdown_timeout
        )


if __name__ == "__main__":
    asyncio.run(main())
