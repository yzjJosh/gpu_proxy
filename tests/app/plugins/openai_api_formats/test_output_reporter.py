"""Tests for reporting model output to the request trace context."""

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.plugins.openai_api_formats.chat_completions import ChatCompletionsAPIFormat
from app.plugins.openai_api_formats.output_reporter import (
    OutputReporter,
    count_tokens,
    load_tokenizer,
)
from app.telemetry.tracing import LLMRequest, start_span, use_request_trace_context
from tests.app.conftest import find_spans_by_name, sse_delta_content, sse_done, sse_event, sse_usage

_HTTP_OK = 200
_ANSWER = "a short answer"
_USAGE = (12, 4, 16)


async def _report(
    exporter: InMemorySpanExporter, chunks: list[bytes], is_claimed: bool = True
) -> dict[str, str | int | float]:
    """Report chunks of one answer and return the attributes of its LLM span."""
    with (
        start_span("gpu_proxy.request") as span,
        use_request_trace_context("llm", span) as request_context,
    ):
        request_context.begin_llm_request(LLMRequest("gen_ai.chat", "chat", "requested", None))
        reporter = OutputReporter(ChatCompletionsAPIFormat(), request_context)
        request_context.record_call_start("llm", "target")
        request_context.record_call_status(0, _HTTP_OK)
        if is_claimed:
            reporter.claim_output()
        for chunk in chunks:
            reporter.report_chunk(chunk, False)
        reporter.report_chunk(b"", True)
    [llm_span] = find_spans_by_name(exporter, "gen_ai.chat")
    return dict(llm_span.attributes)


class TestCountTokens:
    """count_tokens estimates tokens with one shared tokenizer."""

    @pytest.mark.parametrize("text", ["", _ANSWER, "<|endoftext|>"])
    async def test_matches_the_tokenizer(self, text: str) -> None:
        """The count is the number of tokens the tokenizer makes."""
        assert count_tokens(text) == len(load_tokenizer().encode(text, allowed_special="all"))


class TestOutputReporter:
    """OutputReporter sends text counts, usage and model to the context."""

    async def test_reports_split_events(self, span_exporter: InMemorySpanExporter) -> None:
        """Events cut in the middle are still reported once."""
        reply = sse_event({"model": "served", "choices": [{"delta": {"content": _ANSWER}}]}) + sse_done()
        attrs = await _report(span_exporter, [reply[:20], reply[20:]])
        assert attrs["gpu_proxy.llm.estimated_output_tokens"] == count_tokens(_ANSWER)
        assert attrs["gen_ai.response.model"] == "served"
        assert attrs["gpu_proxy.llm.ttft_ms"] >= 0

    async def test_reports_usage(self, span_exporter: InMemorySpanExporter) -> None:
        """Usage from the server is sent as reported usage."""
        attrs = await _report(span_exporter, [sse_delta_content("1", _ANSWER) + sse_usage(*_USAGE)])
        assert attrs["gen_ai.usage.is_reported"] is True
        assert attrs["gen_ai.usage.input_tokens"] == _USAGE[0]
        assert attrs["gen_ai.usage.output_tokens"] == _USAGE[1]

    async def test_reports_nothing_without_a_claim(self, span_exporter: InMemorySpanExporter) -> None:
        """A reporter that did not claim the answer stays silent."""
        attrs = await _report(span_exporter, [sse_delta_content("1", _ANSWER)], is_claimed=False)
        assert attrs["gpu_proxy.llm.estimated_output_tokens"] == 0
        assert "gpu_proxy.llm.ttft_ms" not in attrs

    @pytest.mark.parametrize(
        "broken",
        [b"data: {broken\n\n", b"data: []\n\n", sse_event({"choices": [{"delta": "text"}]})],
        ids=["not-json", "not-an-object", "wrong-shape"],
    )
    @pytest.mark.parametrize("is_same_chunk", [True, False], ids=["same-chunk", "next-chunk"])
    async def test_broken_event_does_not_stop_later_events(
        self, span_exporter: InMemorySpanExporter, broken: bytes, is_same_chunk: bool
    ) -> None:
        """A broken event raises nothing, and the events after it are reported."""
        answer = sse_delta_content("1", _ANSWER) + sse_usage(*_USAGE)
        attrs = await _report(span_exporter, [broken + answer] if is_same_chunk else [broken, answer])
        assert attrs["gen_ai.usage.output_tokens"] == _USAGE[1]
        assert "gpu_proxy.llm.ttft_ms" in attrs
