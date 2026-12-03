"""Platform-specific and cross-platform helpers."""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def set_process_priority() -> None:
    """Lower process priority to keep the system responsive (best effort)."""
    try:
        os.nice(15)
    except (AttributeError, OSError) as e:
        logger.debug("Could not lower process priority: %s", e)
