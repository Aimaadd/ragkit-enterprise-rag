import asyncio

from ragkit.observability.tracers.metrics import MetricsTracer


async def test_span_closed_from_another_context_does_not_raise():
    """StreamingResponse resumes the answer generator in a different Context per step."""
    tracer = MetricsTracer()

    async def answer_stream():
        async with tracer.span("rag.request"):
            async with tracer.span("generation"):
                yield "token"
        yield "done"

    gen = answer_stream()
    assert await asyncio.create_task(gen.__anext__()) == "token"
    assert await asyncio.create_task(gen.__anext__()) == "done"
    assert tracer._current.get() is None
