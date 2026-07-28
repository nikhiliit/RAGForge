"""Library exceptions."""


class RagForgeError(Exception):
    """Base library error."""


class ConfigurationError(RagForgeError, EnvironmentError):
    """Required configuration is missing or invalid."""


class IngestionError(RagForgeError):
    """A document cannot be ingested."""


class IngestionLimitError(IngestionError):
    """An ingestion safety limit was exceeded."""


class UnsafeQueryError(RagForgeError):
    """A generated query failed a safety guard."""


class UnsupportedBackendError(ConfigurationError, ValueError):
    """A requested provider backend is unsupported."""
