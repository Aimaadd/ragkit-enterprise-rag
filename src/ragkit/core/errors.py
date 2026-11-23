class RagkitError(Exception):
    """Base error for the platform."""


class ConfigError(RagkitError):
    pass


class UnknownComponentError(ConfigError):
    pass


class MissingDependencyError(RagkitError):
    def __init__(self, module: str, extra: str):
        super().__init__(
            f"Optional dependency '{module}' is not installed. "
            f"Install it with: uv sync --extra {extra}  (or pip install 'ragkit[{extra}]')"
        )
        self.module = module
        self.extra = extra


class ConnectorError(RagkitError):
    pass


class IngestionError(RagkitError):
    pass


class RetrievalError(RagkitError):
    pass


class LLMError(RagkitError):
    pass


class AccessDeniedError(RagkitError):
    pass


class GuardrailViolation(RagkitError):
    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


def optional_import(module: str, extra: str):
    """Import an optional dependency or raise a helpful MissingDependencyError."""
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise MissingDependencyError(module, extra) from exc
