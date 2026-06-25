import logging
from app.core.schemas import LoopIterationLog


logger = logging.getLogger("loopllama")


def configure_logging() -> None:
    if not logger.handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def log_iteration(entry: LoopIterationLog) -> None:
    logger.info(
        "phase=%s loop=%s draft_length=%s issue_count=%s quality=%.3f confidence=%.3f elapsed_ms=%.2f",
        entry.phase,
        entry.loop_index,
        entry.draft_length,
        entry.issue_count,
        entry.quality_score,
        entry.confidence,
        entry.elapsed_ms,
    )
