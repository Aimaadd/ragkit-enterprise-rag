from ragkit.core.observability import NoopTracer
from ragkit.core.registry import register

register("tracer", "noop")(NoopTracer)

__all__ = ["NoopTracer"]
