"""Configure public application logging without enabling provider SDK logs."""

import logging
import re


def configure_app_logging() -> None:
    """Use the host's logging pipeline, or stderr for default Uvicorn.

    Only application namespaces are configured. Repeated startup calls do not
    add duplicate handlers or change root or third-party logger levels.
    """
    for name in ("rag.api", "cookr_widget", "deploy.runtime"):
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        if not logger.hasHandlers():
            handler = logging.StreamHandler()
            handler.setLevel(logging.INFO)
            handler.setFormatter(logging.Formatter(
                "%(levelname)s %(name)s %(message)s"
            ))
            logger.addHandler(handler)


def exception_type(exc: BaseException) -> str:
    """Expose only a bounded exception class name, never its message or traceback."""
    name = type(exc).__name__
    return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", name) else "Exception"


def http_error_level(status: int) -> int:
    """Server failures and throttling must be visible at WARNING or above."""
    return logging.WARNING if status >= 500 or status == 429 else logging.INFO
