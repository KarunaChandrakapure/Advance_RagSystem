import json
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from rag.config import LOG_FILE, LOG_FORMAT, LOG_LEVEL


_request_id = ContextVar("request_id", default="-")


def get_request_id():
    return _request_id.get()


def set_request_id(request_id):
    return _request_id.set(request_id or "-")


def reset_request_id(token):
    _request_id.reset(token)


class RequestIdFilter(logging.Filter):
    def filter(self, record):
        record.request_id = get_request_id()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, ensure_ascii=False)


def build_formatter():
    if LOG_FORMAT == "json":
        return JsonFormatter()

    return logging.Formatter(
        "%(asctime)s|%(levelname)s|request_id=%(request_id)s|%(message)s"
    )


def build_handlers():
    formatter = build_formatter()
    request_filter = RequestIdFilter()

    log_path = Path(LOG_FILE)
    if log_path.parent != Path("."):
        log_path.parent.mkdir(parents=True, exist_ok=True)

    handlers = [
        logging.FileHandler(log_path, encoding="utf8"),
        logging.StreamHandler(),
    ]

    for handler in handlers:
        handler.setFormatter(formatter)
        handler.addFilter(request_filter)

    return handlers


logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    handlers=build_handlers(),
    force=True,
)
logger = logging.getLogger(__name__)


@contextmanager
def log_time(process_name):
    start_time = time.perf_counter()
    logger.info("Started:%s", process_name)
    try:
        yield
    finally:
        end_time = time.perf_counter()
        logger.info(
            "Finished:%s| Time taken: %.2f seconds",
            process_name,
            end_time - start_time,
        )
