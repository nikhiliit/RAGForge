"""Optional structured logging and OpenTelemetry helpers."""

import json
import logging
import os
from contextlib import nullcontext
from datetime import UTC, datetime


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class ColorFormatter(logging.Formatter):
    """Readable terminal formatter with event-sensitive ANSI colors."""

    _RESET = "\033[0m"
    _DIM = "\033[2m"
    _BOLD = "\033[1m"
    _COLORS = {
        logging.DEBUG: "\033[90m",
        logging.INFO: "\033[36m",
        logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m",
        logging.CRITICAL: "\033[1;31m",
    }

    def __init__(self, *, colors: bool = True) -> None:
        super().__init__()
        self.colors = colors

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.now(UTC).astimezone().strftime("%H:%M:%S")
        message = record.getMessage()
        if not self.colors:
            return f"{timestamp} {record.levelname:<8} {record.name}: {message}"

        level_color = self._COLORS.get(record.levelno, self._RESET)
        if "_failed" in message or message.startswith("run_failed"):
            message_color = "\033[31m"
        elif "_completed" in message or message.startswith("config_metrics"):
            message_color = "\033[32m"
        elif message.startswith("pipeline_") or message.startswith("ablation_"):
            message_color = self._BOLD
        else:
            message_color = ""
        return (
            f"{self._DIM}{timestamp}{self._RESET} "
            f"{level_color}{record.levelname:<8}{self._RESET} "
            f"{self._DIM}{record.name}{self._RESET}: "
            f"{message_color}{message}{self._RESET if message_color else ''}"
        )


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    log_format = os.getenv("RAG_LOG_FORMAT", "color").casefold()
    if log_format == "json":
        handler.setFormatter(JsonFormatter())
    elif log_format in {"color", "coloured", "colored"}:
        force_colors = os.getenv("RAG_FORCE_COLORS", "0").casefold() in {
            "1",
            "true",
            "yes",
            "on",
        }
        stream_is_tty = bool(getattr(handler.stream, "isatty", lambda: False)())
        use_colors = force_colors or stream_is_tty
        handler.setFormatter(ColorFormatter(colors=use_colors))
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        handlers=[handler],
        force=True,
    )


def span(name: str, **attributes):
    try:
        from opentelemetry import trace

        return trace.get_tracer("ragforge").start_as_current_span(name, attributes=attributes)
    except ImportError:
        return nullcontext()


def configure_telemetry(service_name: str = "ragforge") -> None:
    """Enable OTLP traces when OTEL_EXPORTER_OTLP_ENDPOINT is configured."""
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logging.getLogger(__name__).warning(
            "OTLP endpoint configured but OpenTelemetry SDK is not installed"
        )
        return
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
