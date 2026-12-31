"""One-shot background worker for GitHub Actions.

Run from the server directory:
    python -m app.worker

Each invocation recovers abandoned jobs, claims at most one queued job, and
exits. GitHub Actions schedules invocations; PostgreSQL is shared with Vercel.
"""
from __future__ import annotations

import logging
import sys

from . import db
from .config import settings
from .jobs import run_one

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("jagx.worker")


def main() -> int:
    if not settings.database_url:
        logger.error("JAGX_DATABASE_URL is required; refusing to use ephemeral SQLite.")
        return 2

    try:
        db.init_db()
        recovered = db.interrupt_stale_background_jobs()
        if recovered:
            logger.warning("Marked %s abandoned job(s) interrupted; they were not replayed.", recovered)
        worked = run_one()
        logger.info("Worker invocation complete; job_claimed=%s", worked)
        return 0
    except Exception:
        logger.exception("Background worker invocation failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
