import json
import logging
from logging.config import dictConfig
from pathlib import Path

from app.logger.filters import RequestIdFilter


class LogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        rag_event = getattr(record, "rag_event", None)
        if rag_event is not None:
            return json.dumps(rag_event, ensure_ascii=False)
        return super().format(record)


def setup_logging(level: str = "INFO") -> None:
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {
                    "()": LogFormatter,
                    "fmt": "%(asctime)s | %(levelname)-8s | %(request_id)s | %(name)s | %(message)s",
                    "datefmt": "%Y-%m-%d %H:%M:%S",
                },
            },
            "filters": {"request_id": {"()": RequestIdFilter}},
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "default",
                    "level": level,
                    "filters": ["request_id"],
                },
                "file": {
                    "class": "logging.handlers.RotatingFileHandler",
                    "formatter": "default",
                    "filename": str(log_dir / "constitution-rag.log"),
                    "maxBytes": 5_000_000,
                    "backupCount": 3,
                    "encoding": "utf-8",
                    "level": "DEBUG",
                    "filters": ["request_id"],
                },
            },
            "root": {"handlers": ["console", "file"], "level": "INFO"},
            "loggers": {
                "app": {"level": "DEBUG"},
                "uvicorn": {"propagate": True},
                "uvicorn.access": {"propagate": True},
            },
        }
    )
