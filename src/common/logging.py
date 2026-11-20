"""Consistent logging setup for CLIs and library code."""

from __future__ import annotations

import logging
from pathlib import Path

from src.common.paths import project_root

LOGGER_NAME = "seqrec"
_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    level: str | int = "INFO",
    *,
    log_file: str | Path | None = None,
) -> logging.Logger:
    """Configure the project logger once and return it.

    Calling this function repeatedly replaces only the handlers owned by the
    project logger, so test runners keep their own capture handlers intact.
    """

    logger = logging.getLogger(LOGGER_NAME)
    numeric_level = logging.getLevelName(level.upper()) if isinstance(level, str) else level
    if not isinstance(numeric_level, int):
        raise ValueError(f"Unknown logging level: {level!r}")

    logger.setLevel(numeric_level)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)

    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    if log_file is not None:
        destination = Path(log_file).expanduser()
        if not destination.is_absolute():
            destination = project_root() / destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(destination, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child of the project logger (``seqrec.<name>``)."""

    if not name or name == LOGGER_NAME:
        return logging.getLogger(LOGGER_NAME)
    if name.startswith(f"{LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")
