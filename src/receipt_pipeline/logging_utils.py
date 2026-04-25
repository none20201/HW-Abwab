from __future__ import annotations

import logging


def configure_logging(level: str) -> None:
    root_logger = logging.getLogger()
    normalized_level = getattr(logging, level.upper(), logging.INFO)

    if not root_logger.handlers:
        logging.basicConfig(
            level=normalized_level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
        return

    root_logger.setLevel(normalized_level)

