"""Tests for W3C trace extraction, request contexts, and span helpers."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from contextlib import contextmanager
from typing import Iterator

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from app.plugins.openai_api_formats.base import TokenUsage
from app.telemetry.setup import shutdown_telemetry
from app.telemetry.tracing import (
    LLMRequest,
    RequestTraceContext,
    get_request_trace_context,
    record_exception,
    set_current_span_attributes,
    set_request_span_attributes,
    start_span,
    use_extracted_trace_context,
    use_request_trace_context,
)
from tests.app.conftest import find_spans_by_name, format_parent_span_id_hex

_SAMPLE_TRACE_ID_HEX = "4bf92f3577b34da6a3ce929d0e0e4736"
_SAMPLE_PARENT_SPAN_ID_HEX = "00f067aa0ba902b7"
_SAMPLE_TRACEPARENT = f"00-{_SAMPLE_TRACE_ID_HEX}-{_SAMPLE_PARENT_SPAN_ID_HEX}-01"
_INITIAL_REMAINING_VRAM_MIB = 16384
_LATER_REMAINING_VRAM_MIB = 8192
_FIRST_QUEUE_WAIT_MS = 12.5
_SECOND_QUEUE_WAIT_MS = 7.5
_NEGATIVE_QUEUE_WAIT_MS = -5.0
_HTTP_OK = 200
_HTTP_BAD_GATEWAY = 502


_HTTP_BAD_REQUEST = 400
_PROMPT_TOKENS = 100
_FIRST_USAGE = TokenUsage(input_tokens=30, output_tokens=5, total_tokens=35, reasoning_tokens=None)
_SECOND_USAGE = TokenUsage(input_tokens=40, output_tokens=8, total_tokens=48, reasoning_tokens=3)
_ESTIMATED_OUTPUT_TOKENS = 9
_SLOW_PREFILL_S = 0.08
_SLOW_PREFILL_MS = 80.0


def _make_llm_request(prompt_tokens: int | None = _PROMPT_TOKENS) -> LLMRequest:
    """A chat request whose prompt count is done, or missing when None."""
    if prompt_tokens is None:
        return LLMRequest("gen_ai.chat", "chat", "requested", None)
    count: Future[int | None] = Future()
    count.set_result(prompt_tokens)
    return LLMRequest("gen_ai.chat", "chat", "requested", count)


@contextmanager
def _trace_llm_request(prompt_tokens: int | None = _PROMPT_TOKENS) -> Iterator[RequestTraceContext]:
    """Run a block inside one traced chat request."""
    with (
        start_span("gpu_proxy.request", kind=SpanKind.SERVER) as span,
        use_request_trace_context("llm", span) as request_context,
    ):
        request_context.begin_llm_request(_make_llm_request(prompt_tokens))
        yield request_context


def _record_answer(request_context: RequestTraceContext, usage: TokenUsage | None) -> None:
    """Record one answer that starts, sends output and reports usage."""
    retry_count = request_context.retry_count
    request_context.record_call_start("llm-raw", "target")
    request_context.record_call_status(retry_count, _HTTP_OK)
    assert request_context.claim_output(retry_count) is True
    request_context.record_output(retry_count, _ESTIMATED_OUTPUT_TOKENS, usage, "served")


def _get_llm_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    """The only LLM span, which must be a child of the only request span."""
    [llm_span] = find_spans_by_name(exporter, "gen_ai.chat")
    [request_span] = find_spans_by_name(exporter, "gpu_proxy.request")
    assert format_parent_span_id_hex(llm_span) == format(request_span.context.span_id, "016x")
    return llm_span


class TestDisabledTracingNoOp:
    """Tracing helpers act as safe no-ops when telemetry is disabled."""

    async def test_helpers_are_noop_when_telemetry_is_disabled(self) -> None:
        """Span creation, context extraction, and attribute setters do nothing when disabled."""
        await shutdown_telemetry()
        with use_extracted_trace_context({"traceparent": _SAMPLE_TRACEPARENT}):
            with start_span(
                "noop.span", attributes={"sample.key": "value"}, kind=SpanKind.SERVER
            ) as span:
                assert span.is_recording() is False
                set_current_span_attributes({"current.attr": 1})
                record_exception(ValueError("ignored"))
                with use_request_trace_context("llm", span):
                    set_request_span_attributes({"request.attr": 2})
        assert get_request_trace_context() is None


class TestW3CTraceExtraction:
    """W3C traceparent and tracestate headers link incoming spans to caller traces."""

    async def test_extracts_traceparent_and_tracestate_case_insensitively(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """Incoming mixed-case W3C headers set parent trace id, span id, and tracestate."""
        headers = {
            "Traceparent": _SAMPLE_TRACEPARENT,
            "TraceState": "vendor=opaque123",
        }
        with use_extracted_trace_context(headers):
            with start_span("gpu_proxy.request", kind=SpanKind.SERVER):
                pass

        finished = span_exporter.get_finished_spans()
        assert len(finished) == 1
        span = finished[0]
        assert format(span.context.trace_id, "032x") == _SAMPLE_TRACE_ID_HEX
        assert format_parent_span_id_hex(span) == _SAMPLE_PARENT_SPAN_ID_HEX
        assert span.context.trace_state.get("vendor") == "opaque123"

    async def test_missing_or_unrelated_headers_create_root_span(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """Requests without W3C trace headers start a root span with no parent."""
        with use_extracted_trace_context({"Host": "llm.local"}):
            with start_span("gpu_proxy.request", kind=SpanKind.SERVER):
                pass
        with use_extracted_trace_context(None):
            with start_span("gpu_proxy.second", kind=SpanKind.SERVER):
                pass

        finished = span_exporter.get_finished_spans()
        assert [span.name for span in finished] == ["gpu_proxy.request", "gpu_proxy.second"]
        assert finished[0].parent is None
        assert finished[1].parent is None


class TestRequestTraceContext:
    """RequestTraceContext keeps the state of one client request."""

    async def test_admission_keeps_first_snapshot_and_queue_wait_adds_up(self) -> None:
        """The first admission snapshot stays, and queue waits add up."""
        with (
            start_span("gpu_proxy.request") as span,
            use_request_trace_context("llm-thinking", span) as request_context,
        ):
            assert get_request_trace_context() is request_context
            assert request_context.queue_wait_ms is None

            request_context.record_admission(
                "llm",
                service_state_at_entry="warm",
                effective_remaining_vram_mib=_INITIAL_REMAINING_VRAM_MIB,
            )
            request_context.record_admission(
                "llm-raw",
                service_state_at_entry="hot",
                effective_remaining_vram_mib=_LATER_REMAINING_VRAM_MIB,
            )
            assert request_context.leaf_service == "llm-raw"
            assert request_context.service_state_at_entry == "warm"
            assert (
                request_context.effective_remaining_vram_mib
                == _INITIAL_REMAINING_VRAM_MIB
            )

            request_context.record_queue_wait(_FIRST_QUEUE_WAIT_MS)
            request_context.record_queue_wait(_NEGATIVE_QUEUE_WAIT_MS)
            request_context.record_queue_wait(_SECOND_QUEUE_WAIT_MS)
            assert (
                request_context.queue_wait_ms
                == _FIRST_QUEUE_WAIT_MS + _SECOND_QUEUE_WAIT_MS
            )

        assert get_request_trace_context() is None

    async def test_retry_clears_routing_and_old_route_is_ignored(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """A retry forgets the route, and a late route from the old answer is dropped."""
        with _trace_llm_request() as request_context:
            request_context.record_routing(
                route_target="target", gate_decision="target", gate_reason="hot"
            )
            request_context.record_retry("loop_detection")
            request_context.record_routing(route_target="error", retry_count=0)
        [request_span] = find_spans_by_name(span_exporter, "gpu_proxy.request")
        assert "gpu_proxy.route_target" not in request_span.attributes
        assert "gpu_proxy.gate_decision" not in request_span.attributes
        assert "gpu_proxy.gate_reason" not in request_span.attributes


class TestLLMSpan:
    """One LLM request sends one LLM span."""

    async def test_plain_request_sends_no_llm_span(self, span_exporter: InMemorySpanExporter) -> None:
        """A request nobody marked as an LLM request sends only its own span."""
        with (
            start_span("gpu_proxy.request") as span,
            use_request_trace_context("web", span) as request_context,
        ):
            request_context.record_call_start("web", "target")
            assert request_context.claim_output(0) is False
        assert [span.name for span in span_exporter.get_finished_spans()] == ["gpu_proxy.request"]

    async def test_only_the_first_reader_is_accepted(self) -> None:
        """A second claim on the same answer is refused, and a retry opens a new claim."""
        with _trace_llm_request() as request_context:
            assert request_context.claim_output(0) is True
            assert request_context.claim_output(0) is False
            request_context.record_retry("loop_detection")
            assert request_context.claim_output(0) is False
            assert request_context.claim_output(1) is True

    @pytest.mark.parametrize(
        "first_usage, second_usage, prompt_tokens, expected",
        [
            pytest.param(_FIRST_USAGE, _SECOND_USAGE, _PROMPT_TOKENS, (70, 13, False), id="both-reported"),
            pytest.param(_FIRST_USAGE, None, _PROMPT_TOKENS, (130, 14, True), id="one-reported"),
            pytest.param(None, None, _PROMPT_TOKENS, (200, 18, True), id="none-reported"),
            pytest.param(None, None, None, (None, 18, True), id="no-prompt-count"),
        ],
    )
    async def test_rejected_answers_add_up(
        self,
        span_exporter: InMemorySpanExporter,
        first_usage: TokenUsage | None,
        second_usage: TokenUsage | None,
        prompt_tokens: int | None,
        expected: tuple[int | None, int, bool],
    ) -> None:
        """Tokens of rejected answers are summed apart from the final answer."""
        with _trace_llm_request(prompt_tokens) as request_context:
            _record_answer(request_context, first_usage)
            request_context.record_retry("loop_detection")
            _record_answer(request_context, second_usage)
            request_context.record_retry("dup_tool_call")
            _record_answer(request_context, _SECOND_USAGE)
        span = _get_llm_span(span_exporter)
        attrs = span.attributes
        assert attrs["gpu_proxy.llm.discarded_attempts"] == 2
        assert attrs["gpu_proxy.llm.attempt_index"] == 2
        assert (
            attrs.get("gpu_proxy.llm.discarded_input_tokens"),
            attrs["gpu_proxy.llm.discarded_output_tokens"],
            attrs["gpu_proxy.llm.is_discarded_usage_estimated"],
        ) == expected
        assert attrs["gen_ai.usage.output_tokens"] == _SECOND_USAGE.output_tokens
        assert attrs["gpu_proxy.llm.outcome"] == "succeeded"
        assert attrs["gen_ai.response.model"] == "served"

    async def test_no_retry_leaves_out_discarded_tokens(self, span_exporter: InMemorySpanExporter) -> None:
        """Without a retry only the zero attempt count is sent."""
        with _trace_llm_request() as request_context:
            _record_answer(request_context, None)
        attrs = _get_llm_span(span_exporter).attributes
        assert attrs["gpu_proxy.llm.discarded_attempts"] == 0
        assert "gpu_proxy.llm.discarded_input_tokens" not in attrs
        assert "gpu_proxy.llm.discarded_output_tokens" not in attrs
        assert "gpu_proxy.llm.is_discarded_usage_estimated" not in attrs
        assert attrs["gen_ai.usage.is_reported"] is False
        assert attrs["gpu_proxy.llm.estimated_input_tokens"] == _PROMPT_TOKENS
        assert attrs["gpu_proxy.llm.estimated_output_tokens"] == _ESTIMATED_OUTPUT_TOKENS

    async def test_late_reports_of_a_rejected_answer_are_ignored(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """Status, output and errors that carry an old retry count change nothing."""
        with _trace_llm_request() as request_context:
            _record_answer(request_context, _FIRST_USAGE)
            request_context.record_retry("loop_detection")
            _record_answer(request_context, _SECOND_USAGE)
            request_context.record_call_status(0, _HTTP_BAD_GATEWAY)
            request_context.record_output(0, _ESTIMATED_OUTPUT_TOKENS, _FIRST_USAGE, "stale")
            request_context.record_call_end(0, "stale error")
        span = _get_llm_span(span_exporter)
        assert span.status.status_code == StatusCode.UNSET
        assert span.attributes["http.response.status_code"] == _HTTP_OK
        assert span.attributes["gen_ai.response.model"] == "served"
        assert span.attributes["gen_ai.usage.output_tokens"] == _SECOND_USAGE.output_tokens
        assert span.attributes["gpu_proxy.llm.discarded_output_tokens"] == _FIRST_USAGE.output_tokens

    async def test_first_token_time_covers_only_the_final_answer(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """A slow rejected answer does not slow down the reported first token."""
        with _trace_llm_request() as request_context:
            request_context.record_call_start("llm-raw", "target")
            await asyncio.sleep(_SLOW_PREFILL_S)
            request_context.record_output(0, _ESTIMATED_OUTPUT_TOKENS, None, None)
            request_context.record_retry("loop_detection")
            _record_answer(request_context, _SECOND_USAGE)
        span = _get_llm_span(span_exporter)
        assert span.attributes["gpu_proxy.llm.ttft_ms"] < _SLOW_PREFILL_MS
        assert (span.end_time - span.start_time) / 1e6 < _SLOW_PREFILL_MS

    @pytest.mark.parametrize(
        "status_code, error_message, outcome, has_operation, span_status",
        [
            pytest.param(_HTTP_OK, None, "succeeded", True, StatusCode.UNSET, id="ok"),
            pytest.param(_HTTP_BAD_REQUEST, None, "client_error", False, StatusCode.UNSET, id="bad-request"),
            pytest.param(_HTTP_BAD_GATEWAY, None, "upstream_error", True, StatusCode.ERROR, id="bad-gateway"),
            pytest.param(_HTTP_OK, "broke off", "upstream_error", True, StatusCode.ERROR, id="broke-off"),
            pytest.param(None, None, "upstream_error", True, StatusCode.ERROR, id="no-status"),
        ],
    )
    async def test_outcome(
        self,
        span_exporter: InMemorySpanExporter,
        status_code: int | None,
        error_message: str | None,
        outcome: str,
        has_operation: bool,
        span_status: StatusCode,
    ) -> None:
        """The outcome follows the backend call."""
        with _trace_llm_request() as request_context:
            request_context.record_call_start("llm-raw", "target")
            if status_code is not None:
                request_context.record_call_status(0, status_code)
            request_context.record_call_end(0, error_message)
        span = _get_llm_span(span_exporter)
        assert span.attributes["gpu_proxy.llm.outcome"] == outcome
        assert ("gen_ai.operation.name" in span.attributes) is has_operation
        assert span.status.status_code == span_status

    async def test_processing_error_makes_the_answer_fail(self, span_exporter: InMemorySpanExporter) -> None:
        """A plugin error fails the request even when the backend call was fine."""
        with _trace_llm_request() as request_context:
            _record_answer(request_context, _FIRST_USAGE)
            request_context.record_call_end(0, None)
            request_context.record_processing_error("bad event")
        span = _get_llm_span(span_exporter)
        assert span.attributes["gpu_proxy.llm.outcome"] == "upstream_error"
        assert span.status.status_code == StatusCode.ERROR

    @pytest.mark.parametrize(
        "error, outcome",
        [
            pytest.param(asyncio.CancelledError(), "cancelled_client", id="cancelled"),
            pytest.param(RuntimeError("boom"), "upstream_error", id="raised"),
        ],
    )
    async def test_request_that_ends_before_any_call(
        self, span_exporter: InMemorySpanExporter, error: BaseException, outcome: str
    ) -> None:
        """A request with no backend call sends a zero length span without an operation."""
        with pytest.raises(type(error)):
            with _trace_llm_request():
                raise error
        span = _get_llm_span(span_exporter)
        assert span.attributes["gpu_proxy.llm.outcome"] == outcome
        assert span.start_time == span.end_time
        assert "gen_ai.operation.name" not in span.attributes
        assert "gpu_proxy.llm.upstream_role" not in span.attributes
        assert "gpu_proxy.llm.ttft_ms" not in span.attributes

    async def test_fallback_restores_the_earlier_request(self, span_exporter: InMemorySpanExporter) -> None:
        """The failed target leaves no trace on the LLM span of the backup."""
        with _trace_llm_request() as request_context:
            saved = request_context.llm_request
            request_context.begin_llm_request(LLMRequest("gen_ai.responses", "responses", "other", None))
            request_context.record_call_start("other", "target")
            request_context.record_call_status(0, _HTTP_BAD_GATEWAY)
            request_context.record_call_end(0, "bad gateway")
            request_context.record_fallback(saved)
            request_context.record_call_start("llm", "backup")
            request_context.record_call_status(0, _HTTP_OK)
        span = _get_llm_span(span_exporter)
        assert span.attributes["gen_ai.request.model"] == "requested"
        assert span.attributes["gpu_proxy.leaf_service"] == "llm"
        assert span.attributes["gpu_proxy.llm.upstream_role"] == "backup"
        assert span.attributes["gpu_proxy.llm.outcome"] == "succeeded"
        [request_span] = find_spans_by_name(span_exporter, "gpu_proxy.request")
        assert request_span.attributes["gpu_proxy.fallback_triggered"] is True
        assert request_span.attributes["gpu_proxy.llm.model"] == "requested"

    async def test_failed_llm_span_does_not_lose_the_request_span(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """An error while building the LLM span stays inside telemetry."""
        failed_count: Future[int | None] = Future()
        failed_count.set_exception(RuntimeError("count failed"))
        with _trace_llm_request() as request_context:
            request_context.begin_llm_request(LLMRequest("gen_ai.chat", "chat", "requested", failed_count))
            _record_answer(request_context, _FIRST_USAGE)
        [request_span] = find_spans_by_name(span_exporter, "gpu_proxy.request")
        assert request_span.attributes["gpu_proxy.llm.model"] == "served"


class TestSpanAttributeAndExceptionHelpers:
    """Span helpers target the right span and handle inactive states safely."""

    async def test_set_request_span_attributes_targets_entry_span_from_child(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """set_request_span_attributes writes onto the entry span even inside a child span."""
        set_request_span_attributes({"ignored.outside": 1})
        set_current_span_attributes({"ignored.no_span": 1})
        record_exception(RuntimeError("ignored outside span"))

        with (
            start_span("gpu_proxy.request", kind=SpanKind.SERVER) as entry_span,
            use_request_trace_context("llm", entry_span),
        ):
            with start_span("gpu_proxy.child") as _child_span:
                set_current_span_attributes({"child.only": "yes"})
                set_request_span_attributes({"entry.attr": _HTTP_BAD_GATEWAY})
                record_exception(RuntimeError("child failure"))

        finished = span_exporter.get_finished_spans()
        assert [span.name for span in finished] == ["gpu_proxy.child", "gpu_proxy.request"]
        child_span, request_span = finished
        assert child_span.attributes["child.only"] == "yes"
        assert "entry.attr" not in child_span.attributes
        assert child_span.status.status_code == StatusCode.ERROR
        assert "RuntimeError: child failure" in (child_span.status.description or "")
        assert any(event.name == "exception" for event in child_span.events)

        assert request_span.attributes["entry.attr"] == _HTTP_BAD_GATEWAY
        assert "child.only" not in request_span.attributes
        assert request_span.status.status_code == StatusCode.UNSET
