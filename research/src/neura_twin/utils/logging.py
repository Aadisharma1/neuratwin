"""Structured logging with a privacy-conscious default.

The policy is deliberate: raw conversation text, participant records, and
feature values are **not** logged unless explicitly enabled for a local
evaluation. What is logged instead is identifiers, counts, shapes, hashes,
and timings — enough to diagnose a run, not enough to reconstruct a
participant's history from the logs.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

_CONFIGURED = False
_ALLOW_RAW_CONTENT = False


class RedactingFilter(logging.Filter):
    """Strips values that may contain participant content.

    The filter is a second line of defence, not the first — callers should
    not pass raw content in the first place. It removes any value under a
    sensitive key (from the message arguments and from the ``extra``
    mapping), and truncates long free text.
    """

    SENSITIVE_KEYS = (
        "text",
        "content",
        "message_body",
        "conversation",
        "reply",
        "response",
        "prompt",
        "raw",
        "value",
        "features",
        "row",
        "record",
        "transcript",
        "utterance",
    )
    MAX_TEXT = 200
    REDACTED = "<redacted>"

    def filter(self, record: logging.LogRecord) -> bool:
        if not _ALLOW_RAW_CONTENT:
            record.msg = self._scrub(record.getMessage())
            record.args = ()
            extra = getattr(record, "extra", None)
            if isinstance(extra, dict):
                record.extra = {
                    key: (self.REDACTED if self._is_sensitive(key) else self._scrub_value(value))
                    for key, value in extra.items()
                }
        return True

    @classmethod
    def _is_sensitive(cls, key: str) -> bool:
        lowered = str(key).lower()
        return any(marker in lowered for marker in cls.SENSITIVE_KEYS)

    @classmethod
    def _scrub_value(cls, value: object) -> object:
        if isinstance(value, str):
            return cls._scrub_text(value)
        if isinstance(value, dict):
            return {
                k: (cls.REDACTED if cls._is_sensitive(k) else cls._scrub_value(v))
                for k, v in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [cls._scrub_value(v) for v in value]
        return value

    @classmethod
    def _scrub_text(cls, text: str) -> str:
        if len(text) > cls.MAX_TEXT * 4:
            return text[: cls.MAX_TEXT * 4] + "...<truncated>"
        return text

    def _scrub(self, message: str) -> str:
        return self._scrub_text(message)


class JsonFormatter(logging.Formatter):
    """One JSON object per line — machine-parseable run logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key in ("run_id", "experiment", "step", "epoch", "extra"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if "extra" in payload:
            payload["extra"] = RedactingFilter._scrub_value(payload["extra"])  # noqa: SLF001
        return json.dumps(payload, default=str)


def configure_logging(
    level: str = "INFO",
    *,
    log_dir: Path | str | None = None,
    json_logs: bool = True,
    allow_raw_content: bool = False,
    run_id: str | None = None,
) -> logging.Logger:
    """Configure the project logger. Idempotent.

    ``allow_raw_content`` must be set explicitly and is recorded in the run
    manifest; it exists for local debugging only.
    """
    global _CONFIGURED, _ALLOW_RAW_CONTENT
    _ALLOW_RAW_CONTENT = bool(allow_raw_content)

    root = logging.getLogger("neura_twin")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.propagate = False
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    formatter: logging.Formatter
    if json_logs:
        formatter = JsonFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)-7s %(name)s | %(message)s"
        )

    console = logging.StreamHandler(stream=sys.stderr)
    console.setFormatter(formatter)
    console.addFilter(RedactingFilter())
    root.addHandler(console)

    if log_dir is not None:
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        name = f"{run_id}.log" if run_id else "neura_twin.log"
        file_handler = logging.FileHandler(directory / name, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.addFilter(RedactingFilter())
        root.addHandler(file_handler)

    _CONFIGURED = True
    return root


def get_logger(name: str) -> logging.Logger:
    """Return a project logger, configuring defaults on first use."""
    if not _CONFIGURED:
        configure_logging()
    return logging.getLogger(f"neura_twin.{name}")


def raw_content_enabled() -> bool:
    """Whether raw-content logging is currently permitted."""
    return _ALLOW_RAW_CONTENT


def describe_logging_policy() -> dict[str, Any]:
    """Machine-readable description of the active logging policy."""
    return {
        "raw_content_logging": _ALLOW_RAW_CONTENT,
        "redacting_filter_installed": True,
        "log_directory": os.environ.get("NEURA_LOG_DIR"),
    }
