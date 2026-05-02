"""Логирование -- вывод в консоль и файл."""

import logging
import sys
from datetime import datetime

from app.core.config import LOGS_DIR


def setup_logger(name: str = "vkr", level: int = logging.INFO) -> logging.Logger:
    """Создать и настроить логгер с выводом в консоль и файл.

    Args:
        name: Имя логгера.
        level: Уровень логирования.

    Returns:
        Настроенный экземпляр logging.Logger.
    """
    log = logging.getLogger(name)

    # Не добавлять хендлеры повторно при множественных вызовах
    if log.handlers:
        return log

    log.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # -- Console -----------------------------------------------------------
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    log.addHandler(console_handler)

    # -- File (best-effort) ------------------------------------------------
    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_filename = f"vkr_{datetime.now():%Y-%m-%d}.log"
        file_handler = logging.FileHandler(
            LOGS_DIR / log_filename, encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        log.addHandler(file_handler)
    except OSError:
        log.warning("Could not create log file in %s, logging to console only", LOGS_DIR)

    return log


# Ready-to-import logger: from app.core.logger import logger
logger = setup_logger()
